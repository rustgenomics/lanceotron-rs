//! Zero-im2col batched Wide & Deep 1D CNN inference engine for LanceOtron v5_03.
//!
//! Architecture (all 8 BatchNormalization layers algebraically folded into Conv/Dense):
//!   Deep input (B, 2000, 1)
//!     -> Conv1D(70, k=9, same) + LeakyReLU(0.3)                       -> (B, 2000, 70)
//!     -> Conv1D(120, k=6, same) + LeakyReLU(0.3) + MaxPool1D(2)       -> (B, 1000, 120)
//!     -> Conv1D(120, k=6, same) + LeakyReLU(0.3) + MaxPool1D(2)       -> (B, 500, 120)
//!     -> Conv1D(120, k=6, same) + LeakyReLU(0.3) + MaxPool1D(2)       -> (B, 250, 120)
//!     -> Conv1D(120, k=6, same) + LeakyReLU(0.3) + MaxPool1D(2)       -> (B, 125, 120)
//!     -> Dense(10) + LeakyReLU(0.3) + Flatten                         -> (B, 1250)
//!     -> shape_head: Dense(2) + softmax                               -> shape_score
//!   Wide input (B, 12)
//!     -> pvalue_head: Dense(2) + softmax                              -> enrichment_score
//!   Concat([wide(12), deep_flat(1250), pvalue_probs(2)]) = (B, 1264)
//!     -> Dense(70) + LeakyReLU(0.3)
//!     -> Dense(70) + LeakyReLU(0.3)
//!     -> overall_head: Dense(2) + softmax                             -> overall_score
//!
//! Zero-im2col Conv1D(k=6, pad_left=2, pad_right=3):
//!   Each peak in a batch is stored with 2 leading and 3 trailing zero guard rows
//!   (stride `L + 5` rows). That makes all 6 kernel offsets `k = 0..6` contiguous
//!   sub-matrices so the entire batch executes in just 6 large `sgemm` calls with
//!   zero `im2col` allocation or copy.

use crate::blas::{backend_name, sgemm};
use crate::peaks::{DEEP_FEATURES, WIDE_FEATURES};
use crate::weights::ModelWeights;
use rayon::prelude::*;

const PAD_LEFT: usize = 2;
const PAD_RIGHT: usize = 3;
const GUARD: usize = PAD_LEFT + PAD_RIGHT; // 5

#[derive(Debug, Clone, Copy)]
pub struct PeakScores {
    pub overall: f32,
    pub shape: f32,
    pub enrichment: f32,
}

/// Session-scoped CNN execution engine (compiled once and reused across all chromosomes).
pub enum CnnEngine {
    #[cfg(all(target_os = "macos", not(feature = "portable-gemm")))]
    Metal(crate::metal::MetalCnnEngine),
    Cpu {
        batch_size: usize,
    },
}

impl CnnEngine {
    pub fn new(
        weights: &ModelWeights,
        force_cpu: bool,
        batch_size: Option<usize>,
        use_fp16: bool,
    ) -> Self {
        #[cfg(all(target_os = "macos", not(feature = "portable-gemm")))]
        if !force_cpu {
            let metal_bs = batch_size.unwrap_or(256);
            if let Some(eng) = crate::metal::MetalCnnEngine::try_new(weights, metal_bs, use_fp16) {
                return Self::Metal(eng);
            }
        }
        #[cfg(not(all(target_os = "macos", not(feature = "portable-gemm"))))]
        let _ = (weights, force_cpu, use_fp16);

        Self::Cpu {
            batch_size: batch_size.unwrap_or(8).clamp(1, 256),
        }
    }

    pub fn cpu(batch_size: usize) -> Self {
        Self::Cpu {
            batch_size: batch_size.clamp(1, 256),
        }
    }

    pub fn label(&self) -> String {
        match self {
            #[cfg(all(target_os = "macos", not(feature = "portable-gemm")))]
            Self::Metal(m) => m.label(),
            Self::Cpu { .. } => backend_name().to_string(),
        }
    }

    pub fn is_gpu(&self) -> bool {
        match self {
            #[cfg(all(target_os = "macos", not(feature = "portable-gemm")))]
            Self::Metal(_) => true,
            Self::Cpu { .. } => false,
        }
    }

    pub fn batch_size(&self) -> usize {
        match self {
            #[cfg(all(target_os = "macos", not(feature = "portable-gemm")))]
            Self::Metal(m) => m.batch_size(),
            Self::Cpu { batch_size } => *batch_size,
        }
    }

    pub fn score_peaks(
        &self,
        weights: &ModelWeights,
        x_wide: &[f64],
        x_deep: &[f32],
    ) -> Vec<PeakScores> {
        match self {
            #[cfg(all(target_os = "macos", not(feature = "portable-gemm")))]
            Self::Metal(m) => m.score_peaks(weights, x_wide, x_deep),
            Self::Cpu { batch_size } => score_peaks(weights, x_wide, x_deep, *batch_size),
        }
    }
}

/// Reusable scratch buffers for batched forward passes (eliminates per-batch allocations).
struct BatchScratch {
    wide_norm: Vec<f32>,
    deep_norm: Vec<f32>,
    buf_a: Vec<f32>, // up to B * 2005 * 120
    buf_b: Vec<f32>, // up to B * 2005 * 120
    deep_dense_out: Vec<f32>,
    shape_logits: Vec<f32>,
    pvalue_logits: Vec<f32>,
    concat: Vec<f32>,
    wd1_out: Vec<f32>,
    wd2_out: Vec<f32>,
    overall_logits: Vec<f32>,
}

impl BatchScratch {
    fn new(max_batch: usize) -> Self {
        let max_conv_elems = max_batch * (DEEP_FEATURES + GUARD) * 120;
        Self {
            wide_norm: vec![0.0; max_batch * WIDE_FEATURES],
            deep_norm: vec![0.0; max_batch * DEEP_FEATURES],
            buf_a: vec![0.0; max_conv_elems],
            buf_b: vec![0.0; max_conv_elems],
            deep_dense_out: vec![0.0; max_batch * 125 * 10],
            shape_logits: vec![0.0; max_batch * 2],
            pvalue_logits: vec![0.0; max_batch * 2],
            concat: vec![0.0; max_batch * 1264],
            wd1_out: vec![0.0; max_batch * 70],
            wd2_out: vec![0.0; max_batch * 70],
            overall_logits: vec![0.0; max_batch * 2],
        }
    }
}

/// Score all peaks (`n = x_wide.len() / 12`) using batched CNN inference.
///
/// Batches are dispatched across Rayon worker threads (each reusing a single
/// L2-friendly `BatchScratch` via `map_init`), so every Apple Silicon P-core AMX
/// unit (or CPU core) stays saturated with zero GCD barrier overhead on skinny
/// `N=120` Conv1D GEMMs.
pub fn score_peaks(
    weights: &ModelWeights,
    x_wide: &[f64],
    x_deep: &[f32],
    batch_size: usize,
) -> Vec<PeakScores> {
    let n = x_wide.len() / WIDE_FEATURES;
    debug_assert_eq!(x_wide.len(), n * WIDE_FEATURES);
    debug_assert_eq!(x_deep.len(), n * DEEP_FEATURES);
    if n == 0 {
        return Vec::new();
    }

    let bs = batch_size.clamp(1, 256);

    #[cfg(all(not(target_os = "macos"), feature = "openblas", not(feature = "portable-gemm")))]
    {
        let mut scratch = BatchScratch::new(bs);
        let mut all = vec![
            PeakScores {
                overall: 0.0,
                shape: 0.0,
                enrichment: 0.0,
            };
            n
        ];
        let mut start = 0;
        while start < n {
            let b = (n - start).min(bs);
            run_batch(
                weights,
                &x_wide[start * WIDE_FEATURES..(start + b) * WIDE_FEATURES],
                &x_deep[start * DEEP_FEATURES..(start + b) * DEEP_FEATURES],
                b,
                &mut scratch,
                &mut all[start..start + b],
                true,
            );
            start += b;
        }
        all
    }

    #[cfg(not(all(not(target_os = "macos"), feature = "openblas", not(feature = "portable-gemm"))))]
    {
        // Reuse one BatchScratch per rayon worker thread via `map_init` and disable
        // nested inner parallelism to eliminate per-batch heap churn and oversubscription.
        let batch_starts: Vec<usize> = (0..n).step_by(bs).collect();
        let batch_results: Vec<Vec<PeakScores>> = batch_starts
            .par_iter()
            .map_init(
                || BatchScratch::new(bs),
                |scratch, &start| {
                    let b = (n - start).min(bs);
                    let mut out = vec![
                        PeakScores {
                            overall: 0.0,
                            shape: 0.0,
                            enrichment: 0.0,
                        };
                        b
                    ];
                    run_batch(
                        weights,
                        &x_wide[start * WIDE_FEATURES..(start + b) * WIDE_FEATURES],
                        &x_deep[start * DEEP_FEATURES..(start + b) * DEEP_FEATURES],
                        b,
                        scratch,
                        &mut out,
                        false,
                    );
                    out
                },
            )
            .collect();
        let mut all = Vec::with_capacity(n);
        for chunk in batch_results {
            all.extend_from_slice(&chunk);
        }
        all
    }
}

fn run_batch(
    w: &ModelWeights,
    x_wide_raw: &[f64],
    x_deep_raw: &[f32],
    b: usize,
    sc: &mut BatchScratch,
    out: &mut [PeakScores],
    parallel_inner: bool,
) {
    let alpha = w.leaky_alpha;

    // 1. Scale wide & deep inputs
    if parallel_inner {
        sc.wide_norm[..b * WIDE_FEATURES]
            .par_chunks_exact_mut(WIDE_FEATURES)
            .zip(sc.deep_norm[..b * DEEP_FEATURES].par_chunks_exact_mut(DEEP_FEATURES))
            .enumerate()
            .for_each(|(i, (w_out, d_out))| {
                w.transform_wide_row(&x_wide_raw[i * WIDE_FEATURES..(i + 1) * WIDE_FEATURES], w_out);
                w.transform_deep_row(&x_deep_raw[i * DEEP_FEATURES..(i + 1) * DEEP_FEATURES], d_out);
            });
    } else {
        for i in 0..b {
            w.transform_wide_row(
                &x_wide_raw[i * WIDE_FEATURES..(i + 1) * WIDE_FEATURES],
                &mut sc.wide_norm[i * WIDE_FEATURES..(i + 1) * WIDE_FEATURES],
            );
            w.transform_deep_row(
                &x_deep_raw[i * DEEP_FEATURES..(i + 1) * DEEP_FEATURES],
                &mut sc.deep_norm[i * DEEP_FEATURES..(i + 1) * DEEP_FEATURES],
            );
        }
    }

    // 2. Conv1 (L=2000, C_in=1, K=9, C_out=70, pad_left=4, pad_right=4) -> buf_a (B, 2005, 70)
    //    Write directly into padded stride (2000 + 5) with zero guard rows ready for Conv2!
    let stride1 = DEEP_FEATURES + GUARD;
    let c1_len = b * stride1 * 70;
    let conv1_peak = |peak_i: usize, dst_peak: &mut [f32]| {
        dst_peak[..PAD_LEFT * 70].fill(0.0);
        dst_peak[(PAD_LEFT + DEEP_FEATURES) * 70..].fill(0.0);

        let src = &sc.deep_norm[peak_i * DEEP_FEATURES..(peak_i + 1) * DEEP_FEATURES];
        for t in 0..DEEP_FEATURES {
            let row = &mut dst_peak[(PAD_LEFT + t) * 70..(PAD_LEFT + t + 1) * 70];
            row.copy_from_slice(&w.conv1_b);
            let k_start = 4_usize.saturating_sub(t);
            let k_end = if t + 4 >= DEEP_FEATURES {
                DEEP_FEATURES + 4 - t
            } else {
                9
            };
            for k in k_start..k_end {
                let xv = src[t + k - 4];
                let kw = &w.conv1_w[k * 70..(k + 1) * 70];
                for c in 0..70 {
                    row[c] += xv * kw[c];
                }
            }
            for v in row.iter_mut() {
                if *v < 0.0 {
                    *v *= alpha;
                }
            }
        }
    };
    if parallel_inner {
        sc.buf_a[..c1_len]
            .par_chunks_exact_mut(stride1 * 70)
            .enumerate()
            .for_each(|(peak_i, dst_peak)| conv1_peak(peak_i, dst_peak));
    } else {
        for (peak_i, dst_peak) in sc.buf_a[..c1_len].chunks_exact_mut(stride1 * 70).enumerate() {
            conv1_peak(peak_i, dst_peak);
        }
    }

    // 3. Conv2 (L=2000, 70->120, k=6) + LeakyReLU + MaxPool(2) -> buf_a (B, 1005, 120)
    conv_k6_lrelu_maxpool(
        &sc.buf_a,
        &mut sc.buf_b,
        b,
        2000,
        70,
        120,
        &w.conv2_w,
        &w.conv2_b,
        alpha,
    );
    lrelu_maxpool2_padded(&sc.buf_b, &mut sc.buf_a, b, 2000, 120, alpha, parallel_inner);

    // 4. Conv3 (L=1000, 120->120, k=6) + LeakyReLU + MaxPool(2) -> buf_a (B, 505, 120)
    conv_k6_lrelu_maxpool(
        &sc.buf_a,
        &mut sc.buf_b,
        b,
        1000,
        120,
        120,
        &w.conv3_w,
        &w.conv3_b,
        alpha,
    );
    lrelu_maxpool2_padded(&sc.buf_b, &mut sc.buf_a, b, 1000, 120, alpha, parallel_inner);

    // 5. Conv4 (L=500, 120->120, k=6) + LeakyReLU + MaxPool(2) -> buf_a (B, 255, 120)
    conv_k6_lrelu_maxpool(
        &sc.buf_a,
        &mut sc.buf_b,
        b,
        500,
        120,
        120,
        &w.conv4_w,
        &w.conv4_b,
        alpha,
    );
    lrelu_maxpool2_padded(&sc.buf_b, &mut sc.buf_a, b, 500, 120, alpha, parallel_inner);

    // 6. Conv5 (L=250, 120->120, k=6) + LeakyReLU + MaxPool(2) -> buf_a UN-PADDED (B * 125, 120)
    conv_k6_lrelu_maxpool(
        &sc.buf_a,
        &mut sc.buf_b,
        b,
        250,
        120,
        120,
        &w.conv5_w,
        &w.conv5_b,
        alpha,
    );
    lrelu_maxpool2_dense(&sc.buf_b, &mut sc.buf_a, b, 250, 120, alpha, parallel_inner);

    // 7. deep_dense: (B * 125, 120) @ (120, 10) + b + LeakyReLU -> deep_dense_out (B, 1250)
    let m_dd = b * 125;
    fill_bias(&mut sc.deep_dense_out[..m_dd * 10], &w.deep_dense_b);
    sgemm(
        m_dd,
        10,
        120,
        1.0,
        &sc.buf_a[..m_dd * 120],
        120,
        &w.deep_dense_w,
        10,
        1.0,
        &mut sc.deep_dense_out[..m_dd * 10],
        10,
    );
    for v in &mut sc.deep_dense_out[..m_dd * 10] {
        if *v < 0.0 {
            *v *= alpha;
        }
    }

    // 8. shape_head: (B, 1250) @ (1250, 2) + b -> softmax
    fill_bias(&mut sc.shape_logits[..b * 2], &w.shape_b);
    sgemm(
        b,
        2,
        1250,
        1.0,
        &sc.deep_dense_out[..b * 1250],
        1250,
        &w.shape_w,
        2,
        1.0,
        &mut sc.shape_logits[..b * 2],
        2,
    );

    // 9. pvalue_head: (B, 12) @ (12, 2) + b -> softmax
    fill_bias(&mut sc.pvalue_logits[..b * 2], &w.pvalue_b);
    sgemm(
        b,
        2,
        12,
        1.0,
        &sc.wide_norm[..b * 12],
        12,
        &w.pvalue_w,
        2,
        1.0,
        &mut sc.pvalue_logits[..b * 2],
        2,
    );

    // 10. Softmax shape & pvalue heads + assemble concat([wide(12), deep_flat(1250), pvalue_probs(2)])
    for i in 0..b {
        let (sh0, _) = softmax2(sc.shape_logits[i * 2], sc.shape_logits[i * 2 + 1]);
        let (pv0, pv1) = softmax2(sc.pvalue_logits[i * 2], sc.pvalue_logits[i * 2 + 1]);
        out[i].shape = sh0;
        out[i].enrichment = pv0;

        let dst = &mut sc.concat[i * 1264..(i + 1) * 1264];
        dst[0..12].copy_from_slice(&sc.wide_norm[i * 12..(i + 1) * 12]);
        dst[12..1262].copy_from_slice(&sc.deep_dense_out[i * 1250..(i + 1) * 1250]);
        dst[1262] = pv0;
        dst[1263] = pv1;
    }

    // 11. wd_dense1: (B, 1264) @ (1264, 70) + b + LeakyReLU
    fill_bias(&mut sc.wd1_out[..b * 70], &w.wd1_b);
    sgemm(
        b,
        70,
        1264,
        1.0,
        &sc.concat[..b * 1264],
        1264,
        &w.wd1_w,
        70,
        1.0,
        &mut sc.wd1_out[..b * 70],
        70,
    );
    for v in &mut sc.wd1_out[..b * 70] {
        if *v < 0.0 {
            *v *= alpha;
        }
    }

    // 12. wd_dense2: (B, 70) @ (70, 70) + b + LeakyReLU
    fill_bias(&mut sc.wd2_out[..b * 70], &w.wd2_b);
    sgemm(
        b,
        70,
        70,
        1.0,
        &sc.wd1_out[..b * 70],
        70,
        &w.wd2_w,
        70,
        1.0,
        &mut sc.wd2_out[..b * 70],
        70,
    );
    for v in &mut sc.wd2_out[..b * 70] {
        if *v < 0.0 {
            *v *= alpha;
        }
    }

    // 13. overall_head: (B, 70) @ (70, 2) + b -> softmax
    fill_bias(&mut sc.overall_logits[..b * 2], &w.overall_b);
    sgemm(
        b,
        2,
        70,
        1.0,
        &sc.wd2_out[..b * 70],
        70,
        &w.overall_w,
        2,
        1.0,
        &mut sc.overall_logits[..b * 2],
        2,
    );
    for i in 0..b {
        let (ov0, _) = softmax2(sc.overall_logits[i * 2], sc.overall_logits[i * 2 + 1]);
        out[i].overall = ov0;
    }
}

/// Zero-im2col 6-GEMM Conv1D (`kernel_size = 6, padding = "same"`, `pad_left = 2, pad_right = 3`).
/// `x_padded` has shape `(b, l + 5, c_in)` with guard rows zeroed;
/// writes unactivated conv output into `y_padded` rows `2 .. b*(l+5) - 3`.
#[allow(clippy::too_many_arguments)]
fn conv_k6_lrelu_maxpool(
    x_padded: &[f32],
    y_padded: &mut [f32],
    b: usize,
    l: usize,
    c_in: usize,
    c_out: usize,
    weight: &[f32],
    bias: &[f32],
    _alpha: f32,
) {
    let total_rows = b * (l + GUARD);
    let m = total_rows - GUARD;
    let y_slice = &mut y_padded[PAD_LEFT * c_out..(PAD_LEFT + m) * c_out];
    fill_bias(y_slice, bias);

    let w_stride = c_in * c_out;
    for k in 0..6 {
        let a_slice = &x_padded[k * c_in..(k + m) * c_in];
        let w_k = &weight[k * w_stride..(k + 1) * w_stride];
        sgemm(m, c_out, c_in, 1.0, a_slice, c_in, w_k, c_out, 1.0, y_slice, c_out);
    }
}

/// Fused LeakyReLU + MaxPool1D(2) from `y_padded` `(B, L+5, C)` -> `x_next` `(B, L/2+5, C)`
/// with guard rows zeroed for the next `k=6` Conv1D layer.
fn lrelu_maxpool2_padded(
    y_padded: &[f32],
    x_next: &mut [f32],
    b: usize,
    l: usize,
    c: usize,
    alpha: f32,
    parallel_inner: bool,
) {
    let in_stride = (l + GUARD) * c;
    let out_l = l / 2;
    let out_stride = (out_l + GUARD) * c;

    let pool_peak = |peak_i: usize, dst_peak: &mut [f32]| {
        dst_peak[..PAD_LEFT * c].fill(0.0);
        dst_peak[(PAD_LEFT + out_l) * c..].fill(0.0);
        let src_peak = &y_padded[peak_i * in_stride..(peak_i + 1) * in_stride];
        for t in 0..out_l {
            let s0 = &src_peak[(PAD_LEFT + 2 * t) * c..(PAD_LEFT + 2 * t + 1) * c];
            let s1 = &src_peak[(PAD_LEFT + 2 * t + 1) * c..(PAD_LEFT + 2 * t + 2) * c];
            let d = &mut dst_peak[(PAD_LEFT + t) * c..(PAD_LEFT + t + 1) * c];
            for ch in 0..c {
                let v0 = if s0[ch] < 0.0 { s0[ch] * alpha } else { s0[ch] };
                let v1 = if s1[ch] < 0.0 { s1[ch] * alpha } else { s1[ch] };
                d[ch] = if v0 > v1 { v0 } else { v1 };
            }
        }
    };

    if parallel_inner {
        x_next[..b * out_stride]
            .par_chunks_exact_mut(out_stride)
            .enumerate()
            .for_each(|(peak_i, dst_peak)| pool_peak(peak_i, dst_peak));
    } else {
        for (peak_i, dst_peak) in x_next[..b * out_stride].chunks_exact_mut(out_stride).enumerate() {
            pool_peak(peak_i, dst_peak);
        }
    }
}

/// Fused LeakyReLU + MaxPool1D(2) from `y_padded` `(B, L+5, C)` -> dense unpadded `(B * L/2, C)`.
fn lrelu_maxpool2_dense(
    y_padded: &[f32],
    x_next: &mut [f32],
    b: usize,
    l: usize,
    c: usize,
    alpha: f32,
    parallel_inner: bool,
) {
    let in_stride = (l + GUARD) * c;
    let out_l = l / 2;
    let out_stride = out_l * c;

    let pool_peak = |peak_i: usize, dst_peak: &mut [f32]| {
        let src_peak = &y_padded[peak_i * in_stride..(peak_i + 1) * in_stride];
        for t in 0..out_l {
            let s0 = &src_peak[(PAD_LEFT + 2 * t) * c..(PAD_LEFT + 2 * t + 1) * c];
            let s1 = &src_peak[(PAD_LEFT + 2 * t + 1) * c..(PAD_LEFT + 2 * t + 2) * c];
            let d = &mut dst_peak[t * c..(t + 1) * c];
            for ch in 0..c {
                let v0 = if s0[ch] < 0.0 { s0[ch] * alpha } else { s0[ch] };
                let v1 = if s1[ch] < 0.0 { s1[ch] * alpha } else { s1[ch] };
                d[ch] = if v0 > v1 { v0 } else { v1 };
            }
        }
    };

    if parallel_inner {
        x_next[..b * out_stride]
            .par_chunks_exact_mut(out_stride)
            .enumerate()
            .for_each(|(peak_i, dst_peak)| pool_peak(peak_i, dst_peak));
    } else {
        for (peak_i, dst_peak) in x_next[..b * out_stride].chunks_exact_mut(out_stride).enumerate() {
            pool_peak(peak_i, dst_peak);
        }
    }
}

#[inline]
fn fill_bias(dst: &mut [f32], bias: &[f32]) {
    let c = bias.len();
    for row in dst.chunks_exact_mut(c) {
        row.copy_from_slice(bias);
    }
}

#[inline]
fn softmax2(z0: f32, z1: f32) -> (f32, f32) {
    let m = z0.max(z1);
    let e0 = (z0 - m).exp();
    let e1 = (z1 - m).exp();
    let inv = 1.0 / (e0 + e1);
    (e0 * inv, e1 * inv)
}
