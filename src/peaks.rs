//! Single-pass O(N) prefix-sum candidate peak finding, O(1) multi-scale wide feature
//! extraction, 2,000 bp deep signal extraction, and exact Poisson p-values matching
//! upstream LanceOtron v1.2.7.

use rayon::prelude::*;
use statrs::function::gamma::gamma_ur;

pub const DEEP_FEATURES: usize = 2000;
pub const WIDE_FEATURES: usize = 12; // 11 Poisson p-values + seq_depth (read_coverage_rphm)
pub const LAMBDA_COV: usize = 100_000;
pub const LAMBDA_COUNT: usize = 10;
pub const MIN_PEAK_WIDTH: usize = 50;
pub const MAX_PEAK_WIDTH: usize = 2000;
const MAX_RECURSION_LEVEL: usize = 50;

/// Extracted candidate peak features ready for scaling & CNN scoring.
pub struct ChromFeatures {
    pub coords: Vec<(u32, u32)>,
    pub summits: Vec<u32>,
    /// Mean raw coverage across `[start, end)` (used by `callPeaksInput`).
    pub raw_region_means: Vec<f64>,
    /// Row-major `(N, 12)` wide features `[p_chrom, p_10kb..p_100kb, seq_depth]`.
    pub x_wide: Vec<f64>,
    /// Row-major `(N, 2000)` deep features (normalized by `read_coverage_rphm`, `f32` halves RSS).
    pub x_deep: Vec<f32>,
}

/// Build `prefix[0..=n]` where `prefix[i] = sum(cov[0..i])` in `f64` for exact precision.
pub fn build_prefix_sum(cov: &[f32]) -> Vec<f64> {
    let mut prefix = Vec::with_capacity(cov.len() + 1);
    prefix.push(0.0_f64);
    let mut acc = 0.0_f64;
    for &v in cov {
        acc += v as f64;
        prefix.push(acc);
    }
    prefix
}

/// Exact zero-allocation evaluator for LanceOtron's `average_array(cov, window)`
/// backed by the precomputed `f64` prefix sum.
#[derive(Clone, Copy)]
pub struct SmoothView<'a> {
    prefix: &'a [f64],
    n: usize,
    window: usize,
    left_pad: usize,
    right_pad: usize,
    left_val: f64,
    right_val: f64,
    const_mean: Option<f64>,
}

impl<'a> SmoothView<'a> {
    pub fn new(prefix: &'a [f64], requested_window: usize) -> Self {
        let n = prefix.len().saturating_sub(1);
        if n == 0 {
            return Self {
                prefix,
                n: 0,
                window: 1,
                left_pad: 0,
                right_pad: 0,
                left_val: 0.0,
                right_val: 0.0,
                const_mean: Some(0.0),
            };
        }
        let mut w = requested_window;
        if w > n {
            w = n / 10;
        }
        if w == 0 {
            w = 1;
        }
        if w == n {
            return Self {
                prefix,
                n,
                window: w,
                left_pad: 0,
                right_pad: 0,
                left_val: 0.0,
                right_val: 0.0,
                const_mean: Some(prefix[n] / n as f64),
            };
        }
        let left_pad = w / 2;
        let right_pad = w - left_pad;
        let left_val = if left_pad > 0 {
            prefix[left_pad] / left_pad as f64
        } else {
            0.0
        };
        let right_val = if right_pad > 0 {
            (prefix[n] - prefix[n - right_pad]) / right_pad as f64
        } else {
            0.0
        };
        Self {
            prefix,
            n,
            window: w,
            left_pad,
            right_pad,
            left_val,
            right_val,
            const_mean: None,
        }
    }

    #[inline(always)]
    pub fn get(&self, p: usize) -> f64 {
        if let Some(m) = self.const_mean {
            return m;
        }
        if p < self.left_pad {
            self.left_val
        } else if p >= self.n - self.right_pad {
            self.right_val
        } else {
            let hi = p + self.right_pad + 1;
            let lo = p - self.left_pad + 1;
            (self.prefix[hi] - self.prefix[lo]) / self.window as f64
        }
    }
}

/// Find contiguous runs `[s, e)` inside `[range_start, range_end)` where `smooth(p) > threshold`
/// and `e - s >= min_region_size`.
fn find_runs_above(
    smooth: &SmoothView<'_>,
    range_start: usize,
    range_end: usize,
    threshold: f64,
    min_region_size: usize,
) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut in_run = false;
    let mut run_start = range_start;

    for p in range_start..range_end {
        let above = smooth.get(p) > threshold;
        if above {
            if !in_run {
                run_start = p;
                in_run = true;
            }
        } else if in_run {
            if p - run_start >= min_region_size {
                runs.push((run_start, p));
            }
            in_run = false;
        }
    }
    if in_run && range_end - run_start >= min_region_size {
        runs.push((run_start, range_end));
    }
    runs
}

/// Exact equivalent of `label_enriched_regions_dynamic_threshold_width` with zero
/// smoothed-array allocation.
pub fn find_candidate_regions(
    prefix: &[f64],
    window: usize,
    initial_threshold: f64,
    increment: f64,
    max_width: usize,
    min_region_size: usize,
) -> Vec<(u32, u32)> {
    let n = prefix.len().saturating_sub(1);
    if n == 0 || increment <= 0.0 {
        return Vec::new();
    }
    let smooth = SmoothView::new(prefix, window);
    let mut raw = Vec::new();
    recurse_dynamic_threshold(
        &smooth,
        0,
        n,
        initial_threshold,
        increment,
        max_width,
        min_region_size,
        false,
        0,
        &mut raw,
    );
    raw.into_iter().map(|(s, e)| (s as u32, e as u32)).collect()
}

#[allow(clippy::too_many_arguments)]
fn recurse_dynamic_threshold(
    smooth: &SmoothView<'_>,
    slice_start: usize,
    slice_end: usize,
    threshold: f64,
    increment: f64,
    max_width: usize,
    min_region_size: usize,
    recurse: bool,
    mut level: usize,
    out_list: &mut Vec<(usize, usize)>,
) {
    level += 1;
    let enriched = find_runs_above(smooth, slice_start, slice_end, threshold, min_region_size);
    if enriched.is_empty() {
        if recurse {
            out_list.push((slice_start, slice_end));
        }
        return;
    }

    let mut corrected_list = Vec::new();

    for (start_coord, end_coord) in enriched {
        let region_size = end_coord - start_coord;
        if region_size > max_width {
            if level <= MAX_RECURSION_LEVEL {
                let mut sub = Vec::new();
                recurse_dynamic_threshold(
                    smooth,
                    start_coord,
                    end_coord,
                    threshold + increment,
                    increment,
                    max_width,
                    min_region_size,
                    true,
                    level,
                    &mut sub,
                );
                if !sub.is_empty() {
                    corrected_list.extend(sub);
                } else {
                    out_list.push((start_coord, end_coord));
                }
            } else {
                out_list.push((start_coord, end_coord));
            }
        } else {
            out_list.push((start_coord, end_coord));
        }
    }

    if !corrected_list.is_empty() {
        out_list.extend(corrected_list);
    }
}

/// Exact match to upstream `calculate_poisson_pvalue_array`:
/// `-log10(1.0 - scipy.stats.poisson.cdf(enrichment, lambda_val))`, mapping `inf -> 999.0`.
#[inline]
pub fn poisson_neg_log10_p(enrichment: f64, lambda_val: f64) -> f64 {
    if enrichment.is_nan() || lambda_val.is_nan() || lambda_val < 0.0 {
        return f64::NAN;
    }
    if enrichment < 0.0 {
        return 0.0;
    }
    if lambda_val == 0.0 {
        return 999.0;
    }
    let a = enrichment.floor() + 1.0;
    // scipy.stats.poisson.cdf(k, mu) = gammaincc(floor(k) + 1, mu)
    let cdf = gamma_ur(a, lambda_val);
    let surv = 1.0 - cdf;
    if surv <= 0.0 {
        return 999.0;
    }
    let p = -surv.log10();
    if p.is_infinite() || p.is_nan() {
        999.0
    } else if p == 0.0 {
        0.0
    } else {
        p
    }
}

/// Exact match to upstream `utils.calculate_pvalue_from_input`:
/// `-log10(1.0 - scipy.stats.poisson.cdf(max_height, ave_coverage_input))`, capped at `100.0`.
#[inline]
pub fn poisson_input_neg_log10_p(obs_cov: f64, scaled_input_cov: f64) -> f64 {
    let p = poisson_neg_log10_p(obs_cov, scaled_input_cov);
    if p.is_nan() {
        return 0.0;
    }
    if p > 100.0 {
        100.0
    } else {
        p
    }
}

/// Extract wide (12-dim) and deep (2000-dim) features, summits, and raw region means
/// for all candidate coordinates on a chromosome in parallel using O(1) prefix-sum lookups.
pub fn extract_chrom_features(
    cov: &[f32],
    prefix: &[f64],
    coords: Vec<(u32, u32)>,
    read_coverage_rphm: f64,
) -> ChromFeatures {
    let n = cov.len();
    let num = coords.len();
    let inv_rphm = if read_coverage_rphm > 0.0 {
        1.0 / read_coverage_rphm
    } else {
        0.0
    };
    let chrom_mean_norm = if n > 0 {
        (prefix[n] / n as f64) * inv_rphm
    } else {
        0.0
    };
    let lambda_chrom = if read_coverage_rphm > 0.0 {
        // Matches upstream `lanceotron.py:445` (`chrom_mean / seq_depth` where `chrom_mean`
        // is already the mean of `coverage_array = raw / read_coverage_rphm`).
        chrom_mean_norm / read_coverage_rphm
    } else {
        0.0
    };

    let mut summits = vec![0u32; num];
    let mut raw_region_means = vec![0.0_f64; num];
    let mut x_wide = vec![0.0_f64; num * WIDE_FEATURES];
    let mut x_deep = vec![0.0_f32; num * DEEP_FEATURES];

    // Process all candidates in parallel with disjoint mutable output slices
    summits
        .par_iter_mut()
        .zip(raw_region_means.par_iter_mut())
        .zip(x_wide.par_chunks_exact_mut(WIDE_FEATURES))
        .zip(x_deep.par_chunks_exact_mut(DEEP_FEATURES))
        .enumerate()
        .for_each(|(i, (((summit_out, mean_out), wide_row), deep_row))| {
            let (s_u32, e_u32) = coords[i];
            let s = (s_u32 as usize).min(n);
            let e = (e_u32 as usize).min(n);
            if e <= s {
                wide_row[WIDE_FEATURES - 1] = read_coverage_rphm;
                *summit_out = s_u32;
                *mean_out = 0.0;
                return;
            }

            // Summit and max height in one tight linear scan over [s..e)
            let slice = &cov[s..e];
            let mut max_raw = f32::NEG_INFINITY;
            let mut max_rel_idx = 0usize;
            for (idx, &v) in slice.iter().enumerate() {
                if v > max_raw {
                    max_raw = v;
                    max_rel_idx = idx;
                }
            }
            *summit_out = (s + max_rel_idx) as u32;
            *mean_out = (prefix[e] - prefix[s]) / (e - s) as f64;

            let max_height = (max_raw as f64) * inv_rphm;
            if max_height > 0.0 {
                let region_len = e - s;
                let mid = s + region_len / 2;

                // Extract 2000-bp deep window centered at `mid`
                if n < DEEP_FEATURES {
                    let pad = (DEEP_FEATURES - n) / 2;
                    for (dst, &v) in deep_row[pad..pad + n].iter_mut().zip(cov.iter()) {
                        *dst = ((v as f64) * inv_rphm) as f32;
                    }
                } else {
                    let region_start = if mid < DEEP_FEATURES / 2 {
                        0
                    } else if mid + DEEP_FEATURES / 2 > n {
                        n - DEEP_FEATURES
                    } else {
                        mid - DEEP_FEATURES / 2
                    };
                    for (dst, &v) in deep_row
                        .iter_mut()
                        .zip(cov[region_start..region_start + DEEP_FEATURES].iter())
                    {
                        *dst = ((v as f64) * inv_rphm) as f32;
                    }
                }

                // O(1) prefix-sum wide lambdas (10 kb..100 kb radii = 20 kb..200 kb windows)
                let mut lambdas = [0.0_f64; LAMBDA_COUNT + 1];
                lambdas[0] = lambda_chrom;

                if mid >= LAMBDA_COV && mid + LAMBDA_COV <= n {
                    for j in 0..LAMBDA_COUNT {
                        let half_len = (j + 1) * (LAMBDA_COV / LAMBDA_COUNT);
                        let lo = mid - half_len;
                        let hi = mid + half_len;
                        lambdas[j + 1] =
                            ((prefix[hi] - prefix[lo]) * inv_rphm) / (2 * half_len) as f64;
                    }
                } else {
                    // Exact edge-case logic matching `lanceotron.py:463-482`
                    for j in 0..LAMBDA_COUNT {
                        let half_len = (j + 1) * (LAMBDA_COV / LAMBDA_COUNT);
                        if mid >= half_len || mid + half_len <= n {
                            let lo = mid.saturating_sub(half_len);
                            let hi = if mid + half_len <= n { mid } else { n };
                            lambdas[j + 1] = if hi > lo {
                                ((prefix[hi] - prefix[lo]) * inv_rphm) / (hi - lo) as f64
                            } else {
                                f64::NAN
                            };
                        } else {
                            lambdas[j + 1] = lambdas[j];
                        }
                    }
                }

                for j in 0..=LAMBDA_COUNT {
                    wide_row[j] = poisson_neg_log10_p(max_height, lambdas[j]);
                }
            }
            wide_row[WIDE_FEATURES - 1] = read_coverage_rphm;
        });

    ChromFeatures {
        coords,
        summits,
        raw_region_means,
        x_wide,
        x_deep,
    }
}

/// Format a wide p-value column for output TSV identically to upstream `modules.py:115`:
/// `100.0 if x > 10 else x`.
#[inline]
pub fn format_output_pvalue(x: f64) -> f64 {
    if x > 10.0 {
        100.0
    } else {
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_smooth_view_matches_naive_average_array() {
        let cov: Vec<f32> = (0..1000).map(|i| ((i * 7) % 53) as f32).collect();
        let prefix = build_prefix_sum(&cov);
        let w = 40usize;
        let view = SmoothView::new(&prefix, w);

        // Naive numpy-style `average_array`
        let mut c = vec![0.0_f64; cov.len()];
        let mut s = 0.0;
        for (i, &v) in cov.iter().enumerate() {
            s += v as f64;
            c[i] = s;
        }
        let mut naive = c.clone();
        for i in w..cov.len() {
            naive[i] = (c[i] - c[i - w]) / w as f64;
        }
        let lp = w / 2;
        let rp = w - lp;
        let mut out = vec![0.0_f64; cov.len()];
        for i in lp..(cov.len() - rp) {
            out[i] = naive[i - lp + w];
        }
        let left_m = cov[..lp].iter().map(|&x| x as f64).sum::<f64>() / lp as f64;
        let right_m = cov[cov.len() - rp..]
            .iter()
            .map(|&x| x as f64)
            .sum::<f64>()
            / rp as f64;
        for v in &mut out[..lp] {
            *v = left_m;
        }
        for v in &mut out[cov.len() - rp..] {
            *v = right_m;
        }

        for (i, &expected) in out.iter().enumerate() {
            assert!(
                (view.get(i) - expected).abs() < 1e-11,
                "mismatch at {i}: {} vs {}",
                view.get(i),
                expected
            );
        }
    }

    #[test]
    fn test_poisson_tail_edge_cases() {
        // lambda = 0, k >= 0 -> 999
        assert_eq!(poisson_neg_log10_p(5.0, 0.0), 999.0);
        // k = 0, lambda = 1 -> cdf = e^-1 = 0.367879, surv = 0.632121, -log10 = 0.19920
        let p = poisson_neg_log10_p(0.0, 1.0);
        assert!((p - 0.1992002).abs() < 1e-5, "got {p}");
        // Huge enrichment -> underflows 1.0 - cdf -> 999.0
        assert_eq!(poisson_neg_log10_p(100.0, 1.0), 999.0);
        // Input cap at 100.0
        assert_eq!(poisson_input_neg_log10_p(100.0, 1.0), 100.0);
    }
}
