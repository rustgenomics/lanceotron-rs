//! High-level LanceOtron execution pipelines (`callPeaks`, `callPeaksInput`, `scoreBed`)
//! with exact upstream output formatting and memory-efficient per-chromosome streaming.

use crate::bigwig::{is_canonical_chrom, BigWigReader, ChromCoverage};
use crate::fragments::FragmentStore;
use crate::model::{CnnEngine, PeakScores};
use crate::peaks::{
    build_prefix_sum, extract_chrom_features, find_candidate_regions, format_output_pvalue,
    poisson_input_neg_log10_p, ChromFeatures, MAX_PEAK_WIDTH, MIN_PEAK_WIDTH, WIDE_FEATURES,
};
use crate::weights::ModelWeights;
use crate::{LtronError, Result};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

const READ_COVERAGE_FACTOR: f64 = 1e9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Web,
    Bed,
}

#[derive(Debug, Clone)]
pub struct CallPeaksOpts {
    pub file: PathBuf,
    pub cutoff: f64,
    pub format: OutputFormat,
    pub threshold: f64,
    pub window: usize,
    pub folder: PathBuf,
    pub output: Option<PathBuf>,
    pub skip_header: bool,
    pub batch_size: usize,
    pub chrom_sizes: Option<PathBuf>,
    pub include_special_chroms: bool,
}

#[derive(Debug, Clone)]
pub struct CallPeaksInputOpts {
    pub file: PathBuf,
    pub input: PathBuf,
    pub cutoff: f64,
    pub threshold: f64,
    pub window: usize,
    pub folder: PathBuf,
    pub output: Option<PathBuf>,
    pub skip_header: bool,
    pub batch_size: usize,
    pub chrom_sizes: Option<PathBuf>,
    pub include_special_chroms: bool,
}

#[derive(Debug, Clone)]
pub struct ScoreBedOpts {
    pub file: PathBuf,
    pub bed: PathBuf,
    pub folder: PathBuf,
    pub output: Option<PathBuf>,
    pub skip_header: bool,
    pub batch_size: usize,
    pub chrom_sizes: Option<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct RunSummary {
    pub output_path: PathBuf,
    pub chroms_processed: usize,
    pub total_candidates: usize,
    pub total_reported: usize,
}

enum CoverageSource {
    BigWig(BigWigReader),
    Fragments(FragmentStore),
}

impl CoverageSource {
    fn open(path: &Path, chrom_sizes: Option<&Path>, include_special_chroms: bool) -> Result<Self> {
        let lower = path.to_string_lossy().to_ascii_lowercase();
        if lower.ends_with(".bw") || lower.ends_with(".bigwig") {
            Ok(Self::BigWig(BigWigReader::open(path)?))
        } else {
            Ok(Self::Fragments(FragmentStore::load(
                path,
                chrom_sizes,
                include_special_chroms,
            )?))
        }
    }

    fn sum_data(&self) -> f64 {
        match self {
            Self::BigWig(bw) => bw.sum_data,
            Self::Fragments(fs) => fs.sum_data,
        }
    }

    fn chrom_names(&self, include_special: bool) -> Vec<String> {
        let mut names: Vec<String> = match self {
            Self::BigWig(bw) => bw
                .chroms
                .iter()
                .map(|c| c.name.clone())
                .filter(|n| include_special || is_canonical_chrom(n))
                .collect(),
            Self::Fragments(fs) => fs
                .chrom_names()
                .into_iter()
                .filter(|n| include_special || is_canonical_chrom(n))
                .collect(),
        };
        names.sort_by(|a, b| natsort_cmp(a, b));
        names
    }

    fn take_chrom(&mut self, chrom: &str) -> Result<ChromCoverage> {
        match self {
            Self::BigWig(bw) => bw.read_chrom_coverage(chrom),
            Self::Fragments(fs) => fs.take_chrom_coverage(chrom, false),
        }
    }
}

pub fn resolve_output_path(input_file: &Path, folder: &Path, explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        return Ok(p.to_path_buf());
    }
    fs::create_dir_all(folder)?;
    let fname = input_file
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let stem = fname.split('.').next().unwrap_or(fname);
    Ok(folder.join(format!("{stem}_L-tron.bed")))
}

pub fn run_call_peaks(
    opts: &CallPeaksOpts,
    weights: &ModelWeights,
    engine: &CnnEngine,
) -> Result<RunSummary> {
    let mut source = CoverageSource::open(
        &opts.file,
        opts.chrom_sizes.as_deref(),
        opts.include_special_chroms,
    )?;
    let read_coverage_rphm = source.sum_data() / READ_COVERAGE_FACTOR;
    let out_path = resolve_output_path(&opts.file, &opts.folder, opts.output.as_deref())?;
    let chroms = source.chrom_names(opts.include_special_chroms);
    let num_chroms = chroms.len();

    let mut out_file = BufWriter::with_capacity(256 * 1024, File::create(&out_path)?);
    let mut wrote_header = false;
    let mut region_counter: usize = 0;
    let mut total_reported: usize = 0;
    let mut t_io = 0.0_f64;
    let mut t_feat = 0.0_f64;
    let mut t_cnn = 0.0_f64;

    if engine.is_gpu() && chroms.len() > 1 {
        // Pipeline CPU decode + prefix-sum + feature extraction (producer) with
        // Metal GPU CNN scoring + TSV writing (consumer) via a 1-slot bounded channel.
        let (tx, rx) = mpsc::sync_channel::<Result<(String, ChromFeatures, f64, f64)>>(1);
        let window = opts.window;
        let threshold = opts.threshold;

        std::thread::scope(|s| -> Result<()> {
            let producer = s.spawn(move || {
                for chrom in &chroms {
                    let t0 = Instant::now();
                    let chrom_cov = match source.take_chrom(chrom) {
                        Ok(c) => c,
                        Err(e) => {
                            let _ = tx.send(Err(e));
                            return;
                        }
                    };
                    let dt_io = t0.elapsed().as_secs_f64();
                    if chrom_cov.bases_covered == 0 {
                        continue;
                    }
                    let t1 = Instant::now();
                    let prefix = build_prefix_sum(&chrom_cov.cov);
                    let coords = find_candidate_regions(
                        &prefix,
                        window,
                        chrom_cov.exact_chrom_mean * threshold,
                        chrom_cov.exact_chrom_mean,
                        MAX_PEAK_WIDTH,
                        MIN_PEAK_WIDTH,
                    );
                    if coords.is_empty() {
                        continue;
                    }
                    let feats =
                        extract_chrom_features(&chrom_cov.cov, &prefix, coords, read_coverage_rphm);
                    drop(prefix);
                    drop(chrom_cov);
                    let dt_feat = t1.elapsed().as_secs_f64();
                    if tx.send(Ok((chrom.clone(), feats, dt_io, dt_feat))).is_err() {
                        return;
                    }
                }
            });

            for item in rx {
                let (chrom, feats, dt_io, dt_feat) = item?;
                t_io += dt_io;
                t_feat += dt_feat;

                let t2 = Instant::now();
                let scores = engine.score_peaks(weights, &feats.x_wide, &feats.x_deep);
                t_cnn += t2.elapsed().as_secs_f64();

                if !wrote_header && !opts.skip_header {
                    match opts.format {
                        OutputFormat::Web => {
                            writeln!(
                                out_file,
                                "chrom\tstart\tend\toverall_peak_score\tshape_score\tenrichment_score\tmax_coverage_position\tregion_id\tpvalue_chrom\tpvalue_10kb\tpvalue_20kb\tpvalue_30kb\tpvalue_40kb\tpvalue_50kb\tpvalue_60kb\tpvalue_70kb\tpvalue_80kb\tpvalue_90kb\tpvalue_100kb"
                            )?;
                        }
                        OutputFormat::Bed => {
                            writeln!(out_file, "chrom\tstart\tend")?;
                        }
                    }
                    wrote_header = true;
                }

                write_scored_rows(
                    &mut out_file,
                    &chrom,
                    &feats.coords,
                    &feats.summits,
                    &feats.x_wide,
                    &scores,
                    None,
                    opts.cutoff,
                    opts.format,
                    region_counter,
                    &mut total_reported,
                )?;
                region_counter += feats.coords.len();
            }

            let _ = producer.join();
            Ok(())
        })?;
    } else {
        for chrom in &chroms {
            let t0 = Instant::now();
            let chrom_cov = source.take_chrom(chrom)?;
            t_io += t0.elapsed().as_secs_f64();
            if chrom_cov.bases_covered == 0 {
                continue;
            }
            let t1 = Instant::now();
            let prefix = build_prefix_sum(&chrom_cov.cov);
            let coords = find_candidate_regions(
                &prefix,
                opts.window,
                chrom_cov.exact_chrom_mean * opts.threshold,
                chrom_cov.exact_chrom_mean,
                MAX_PEAK_WIDTH,
                MIN_PEAK_WIDTH,
            );
            if coords.is_empty() {
                t_feat += t1.elapsed().as_secs_f64();
                continue;
            }

            let feats = extract_chrom_features(&chrom_cov.cov, &prefix, coords, read_coverage_rphm);
            drop(prefix);
            drop(chrom_cov);
            t_feat += t1.elapsed().as_secs_f64();

            let t2 = Instant::now();
            let scores = engine.score_peaks(weights, &feats.x_wide, &feats.x_deep);
            t_cnn += t2.elapsed().as_secs_f64();

            if !wrote_header && !opts.skip_header {
                match opts.format {
                    OutputFormat::Web => {
                        writeln!(
                            out_file,
                            "chrom\tstart\tend\toverall_peak_score\tshape_score\tenrichment_score\tmax_coverage_position\tregion_id\tpvalue_chrom\tpvalue_10kb\tpvalue_20kb\tpvalue_30kb\tpvalue_40kb\tpvalue_50kb\tpvalue_60kb\tpvalue_70kb\tpvalue_80kb\tpvalue_90kb\tpvalue_100kb"
                        )?;
                    }
                    OutputFormat::Bed => {
                        writeln!(out_file, "chrom\tstart\tend")?;
                    }
                }
                wrote_header = true;
            }

            write_scored_rows(
                &mut out_file,
                chrom,
                &feats.coords,
                &feats.summits,
                &feats.x_wide,
                &scores,
                None,
                opts.cutoff,
                opts.format,
                region_counter,
                &mut total_reported,
            )?;
            region_counter += feats.coords.len();
        }
    }

    out_file.flush()?;
    eprintln!(
        "[lanceotron-rs] phases: decode={:.2}s features={:.2}s cnn={:.2}s",
        t_io, t_feat, t_cnn
    );
    Ok(RunSummary {
        output_path: out_path,
        chroms_processed: num_chroms,
        total_candidates: region_counter,
        total_reported,
    })
}

pub fn run_call_peaks_with_input(
    opts: &CallPeaksInputOpts,
    weights: &ModelWeights,
    engine: &CnnEngine,
) -> Result<RunSummary> {
    let mut source = CoverageSource::open(
        &opts.file,
        opts.chrom_sizes.as_deref(),
        opts.include_special_chroms,
    )?;
    let control_bw = BigWigReader::open(&opts.input)?;
    let read_coverage_total = source.sum_data();
    let read_coverage_rphm = read_coverage_total / READ_COVERAGE_FACTOR;
    let control_total = control_bw.sum_data;
    let depth_ratio = if control_total > 0.0 {
        read_coverage_total / control_total
    } else {
        1.0
    };

    let out_path = resolve_output_path(&opts.file, &opts.folder, opts.output.as_deref())?;
    let chroms = source.chrom_names(opts.include_special_chroms);
    let num_chroms = chroms.len();

    let mut out_file = BufWriter::with_capacity(256 * 1024, File::create(&out_path)?);
    if !opts.skip_header {
        writeln!(
            out_file,
            "chrom\tstart\tend\toverall_peak_score\tshape_score\tenrichment_score\tpvalue_input\tmax_coverage_position\tregion_id\tpvalue_chrom\tpvalue_10kb\tpvalue_20kb\tpvalue_30kb\tpvalue_40kb\tpvalue_50kb\tpvalue_60kb\tpvalue_70kb\tpvalue_80kb\tpvalue_90kb\tpvalue_100kb"
        )?;
    }

    let mut region_counter: usize = 0;
    let mut total_reported: usize = 0;
    let mut t_io = 0.0_f64;
    let mut t_feat = 0.0_f64;
    let mut t_cnn = 0.0_f64;

    for chrom in &chroms {
        let t0 = Instant::now();
        let chrom_cov = source.take_chrom(chrom)?;
        t_io += t0.elapsed().as_secs_f64();
        if chrom_cov.bases_covered == 0 {
            continue;
        }
        let t1 = Instant::now();
        let prefix = build_prefix_sum(&chrom_cov.cov);
        let coords = find_candidate_regions(
            &prefix,
            opts.window,
            chrom_cov.exact_chrom_mean * opts.threshold,
            chrom_cov.exact_chrom_mean,
            MAX_PEAK_WIDTH,
            MIN_PEAK_WIDTH,
        );
        if coords.is_empty() {
            t_feat += t1.elapsed().as_secs_f64();
            continue;
        }

        let feats = extract_chrom_features(&chrom_cov.cov, &prefix, coords, read_coverage_rphm);
        drop(prefix);
        drop(chrom_cov);
        t_feat += t1.elapsed().as_secs_f64();

        let t2 = Instant::now();
        let scores = engine.score_peaks(weights, &feats.x_wide, &feats.x_deep);
        t_cnn += t2.elapsed().as_secs_f64();
        let ctrl_intervals = control_bw.read_control_chrom(chrom)?;

        let input_pvals: Vec<f64> = feats
            .coords
            .iter()
            .zip(feats.raw_region_means.iter())
            .map(|(&(s, e), &avg_cov)| {
                let ctrl_mean = ctrl_intervals.exact_mean(s, e).unwrap_or(0.0);
                poisson_input_neg_log10_p(avg_cov, ctrl_mean * depth_ratio)
            })
            .collect();

        write_scored_rows(
            &mut out_file,
            chrom,
            &feats.coords,
            &feats.summits,
            &feats.x_wide,
            &scores,
            Some(&input_pvals),
            opts.cutoff,
            OutputFormat::Web,
            region_counter,
            &mut total_reported,
        )?;
        region_counter += feats.coords.len();
    }

    out_file.flush()?;
    eprintln!(
        "[lanceotron-rs] phases: decode={:.2}s features={:.2}s cnn={:.2}s",
        t_io, t_feat, t_cnn
    );
    Ok(RunSummary {
        output_path: out_path,
        chroms_processed: num_chroms,
        total_candidates: region_counter,
        total_reported,
    })
}

pub fn run_score_bed(
    opts: &ScoreBedOpts,
    weights: &ModelWeights,
    engine: &CnnEngine,
) -> Result<RunSummary> {
    let mut source = CoverageSource::open(&opts.file, opts.chrom_sizes.as_deref(), true)?;
    let read_coverage_rphm = source.sum_data() / READ_COVERAGE_FACTOR;
    let bed_by_chrom = read_bed_regions(&opts.bed)?;

    let mut chroms: Vec<String> = bed_by_chrom.keys().cloned().collect();
    chroms.sort_by(|a, b| natsort_cmp(a, b));
    let num_chroms = chroms.len();

    let out_path = resolve_output_path(&opts.file, &opts.folder, opts.output.as_deref())?;
    let mut out_file = BufWriter::with_capacity(256 * 1024, File::create(&out_path)?);
    if !opts.skip_header {
        writeln!(
            out_file,
            "chrom\tstart\tend\toverall_peak_score\tshape_score\tenrichment_score\tmax_coverage_position\tregion_id\tpvalue_chrom\tpvalue_10kb\tpvalue_20kb\tpvalue_30kb\tpvalue_40kb\tpvalue_50kb\tpvalue_60kb\tpvalue_70kb\tpvalue_80kb\tpvalue_90kb\tpvalue_100kb"
        )?;
    }

    let mut region_counter: usize = 0;
    let mut total_reported: usize = 0;
    let mut t_io = 0.0_f64;
    let mut t_feat = 0.0_f64;
    let mut t_cnn = 0.0_f64;

    for chrom in &chroms {
        let Some(coords) = bed_by_chrom.get(chrom) else {
            continue;
        };
        if coords.is_empty() {
            continue;
        }
        let t0 = Instant::now();
        let chrom_cov = source.take_chrom(chrom)?;
        t_io += t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let prefix = build_prefix_sum(&chrom_cov.cov);
        let feats =
            extract_chrom_features(&chrom_cov.cov, &prefix, coords.clone(), read_coverage_rphm);
        drop(prefix);
        drop(chrom_cov);
        t_feat += t1.elapsed().as_secs_f64();

        let t2 = Instant::now();
        let scores = engine.score_peaks(weights, &feats.x_wide, &feats.x_deep);
        t_cnn += t2.elapsed().as_secs_f64();
        write_scored_rows(
            &mut out_file,
            chrom,
            &feats.coords,
            &feats.summits,
            &feats.x_wide,
            &scores,
            None,
            f64::NEG_INFINITY,
            OutputFormat::Web,
            region_counter,
            &mut total_reported,
        )?;
        region_counter += feats.coords.len();
    }

    out_file.flush()?;
    eprintln!(
        "[lanceotron-rs] phases: decode={:.2}s features={:.2}s cnn={:.2}s",
        t_io, t_feat, t_cnn
    );
    Ok(RunSummary {
        output_path: out_path,
        chroms_processed: num_chroms,
        total_candidates: region_counter,
        total_reported,
    })
}

#[allow(clippy::too_many_arguments)]
fn write_scored_rows<W: Write>(
    w: &mut W,
    chrom: &str,
    coords: &[(u32, u32)],
    summits: &[u32],
    x_wide: &[f64],
    scores: &[PeakScores],
    input_pvals: Option<&[f64]>,
    cutoff: f64,
    format: OutputFormat,
    region_offset: usize,
    total_reported: &mut usize,
) -> Result<()> {
    for i in 0..coords.len() {
        let sc = scores[i];
        if (sc.overall as f64) <= cutoff {
            continue;
        }
        *total_reported += 1;
        let (s, e) = coords[i];
        if format == OutputFormat::Bed {
            writeln!(w, "{chrom}\t{s}\t{e}")?;
            continue;
        }

        let wide_row = &x_wide[i * WIDE_FEATURES..(i + 1) * WIDE_FEATURES];
        let rid = region_offset + i;
        if let Some(in_p) = input_pvals {
            write!(
                w,
                "{chrom}\t{s}\t{e}\t{}\t{}\t{}\t{}\t{}\t{}",
                sc.overall, sc.shape, sc.enrichment, in_p[i], summits[i], rid
            )?;
        } else {
            write!(
                w,
                "{chrom}\t{s}\t{e}\t{}\t{}\t{}\t{}\t{}",
                sc.overall, sc.shape, sc.enrichment, summits[i], rid
            )?;
        }
        for &pv in &wide_row[..WIDE_FEATURES - 1] {
            write!(w, "\t{}", format_output_pvalue(pv))?;
        }
        writeln!(w)?;
    }
    Ok(())
}

fn read_bed_regions(path: &Path) -> Result<HashMap<String, Vec<(u32, u32)>>> {
    let f = File::open(path)?;
    let mut map: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
    for (lineno, line) in BufReader::new(f).lines().enumerate() {
        let line = line?;
        let s = line.trim();
        if s.is_empty()
            || s.starts_with('#')
            || s.starts_with("track ")
            || s.starts_with("browser ")
        {
            continue;
        }
        let mut parts = s.split('\t');
        let (Some(c), Some(st), Some(en)) = (parts.next(), parts.next(), parts.next()) else {
            return Err(LtronError::InvalidInput(format!(
                "BED line {} has fewer than 3 tab-separated columns",
                lineno + 1
            )));
        };
        let start: u32 = st.parse().map_err(|_| {
            LtronError::InvalidInput(format!("BED line {}: invalid start '{st}'", lineno + 1))
        })?;
        let end: u32 = en.parse().map_err(|_| {
            LtronError::InvalidInput(format!("BED line {}: invalid end '{en}'", lineno + 1))
        })?;
        map.entry(c.to_string()).or_default().push((start, end));
    }
    Ok(map)
}

/// Natural sort order matching Python `natsort.natsorted` (`chr1 < chr2 < chr10 < chrX`).
pub fn natsort_cmp(a: &str, b: &str) -> Ordering {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let (mut i, mut j) = (0, 0);
    while i < ab.len() && j < bb.len() {
        if ab[i].is_ascii_digit() && bb[j].is_ascii_digit() {
            let i0 = i;
            while i < ab.len() && ab[i].is_ascii_digit() {
                i += 1;
            }
            let j0 = j;
            while j < bb.len() && bb[j].is_ascii_digit() {
                j += 1;
            }
            let na: u128 = a[i0..i].parse().unwrap_or(0);
            let nb: u128 = b[j0..j].parse().unwrap_or(0);
            match na.cmp(&nb) {
                Ordering::Equal => match (i - i0).cmp(&(j - j0)) {
                    Ordering::Equal => continue,
                    ord => return ord,
                },
                ord => return ord,
            }
        } else {
            match ab[i].cmp(&bb[j]) {
                Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
                ord => return ord,
            }
        }
    }
    ab.len().cmp(&bb.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_natsort_chroms() {
        let mut c = vec!["chr10", "chr2", "chr1", "chrX", "chr22", "chr9", "chrY"];
        c.sort_by(|a, b| natsort_cmp(a, b));
        assert_eq!(c, vec!["chr1", "chr2", "chr9", "chr10", "chr22", "chrX", "chrY"]);
    }
}
