use clap::{Parser, Subcommand};
use lanceotron_rs::blas::set_blas_threads;
use lanceotron_rs::model::CnnEngine;
use lanceotron_rs::pipeline::{
    run_call_peaks, run_call_peaks_with_input, run_score_bed, CallPeaksInputOpts, CallPeaksOpts,
    OutputFormat, ScoreBedOpts,
};
use lanceotron_rs::weights::ModelWeights;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "lanceotron-rs",
    version,
    about = "High-performance pure-Rust LanceOtron peak caller (exact v5_03 CNN weights)"
)]
struct Cli {
    /// Number of worker threads (0 = auto)
    #[arg(long, global = true, default_value_t = 0)]
    threads: usize,

    /// Optional custom LWT1 weights file (defaults to embedded v5_03 weights)
    #[arg(long, global = true)]
    weights: Option<PathBuf>,

    /// CNN inference batch size (auto: 512 on Metal GPU, 8 on CPU/AMX)
    #[arg(long, global = true)]
    batch_size: Option<usize>,

    /// Force CPU inference backend (disable Metal GPU on macOS)
    #[arg(long, global = true, default_value_t = false)]
    cpu: bool,

    /// Use FP16 convolution compute on Metal GPU (default: exact FP32)
    #[arg(long, global = true, default_value_t = false)]
    fp16: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Call peaks from a bigWig (.bw) or fragments (.fragments.bed.gz) file
    #[command(name = "callPeaks", alias = "call-peaks")]
    CallPeaks {
        /// Input bigWig (.bw) or fragments (.fragments.bed.gz) file
        file: PathBuf,
        /// Peak score cutoff to report region in output file
        #[arg(short = 'c', long = "cutoff", default_value_t = 0.0)]
        cutoff: f64,
        /// Output format: 'web' (full table) or 'bed' (3-column BED)
        #[arg(long = "format", default_value = "web")]
        format: String,
        /// Initial threshold multiplier over chromosome mean for candidate selection
        #[arg(short = 't', long = "threshold", default_value_t = 4.0)]
        threshold: f64,
        /// Window size for rolling mean used for candidate peak selection
        #[arg(short = 'w', long = "window", default_value_t = 400)]
        window: usize,
        /// Output folder
        #[arg(short = 'f', long = "folder", default_value = "./")]
        folder: PathBuf,
        /// Explicit output file path (overrides --folder default naming)
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
        /// Skip writing header line
        #[arg(long = "skipheader", default_value_t = false)]
        skipheader: bool,
        /// Chromosome sizes TSV (optional; used when input is .fragments.bed.gz)
        #[arg(long = "chrom-sizes")]
        chrom_sizes: Option<PathBuf>,
        /// Include non-canonical chromosomes (chrM, chrEBV, chrUn*, *_*)
        #[arg(long = "include-special-chroms", default_value_t = false)]
        include_special_chroms: bool,
    },

    /// Call peaks from a bigWig/fragments file with an input control bigWig track
    #[command(name = "callPeaksInput", alias = "call-peaks-input")]
    CallPeaksInput {
        /// Treatment bigWig (.bw) or fragments (.fragments.bed.gz) file
        file: PathBuf,
        /// Control input bigWig track
        #[arg(short = 'i', long = "input")]
        input: PathBuf,
        /// Optional peak score cutoff (default: report all, matching upstream)
        #[arg(short = 'c', long = "cutoff", default_value_t = f64::NEG_INFINITY)]
        cutoff: f64,
        /// Initial threshold multiplier over chromosome mean
        #[arg(short = 't', long = "threshold", default_value_t = 4.0)]
        threshold: f64,
        /// Rolling mean window size
        #[arg(short = 'w', long = "window", default_value_t = 400)]
        window: usize,
        /// Output folder
        #[arg(short = 'f', long = "folder", default_value = "./")]
        folder: PathBuf,
        /// Explicit output file path
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
        /// Skip writing header line
        #[arg(long = "skipheader", default_value_t = false)]
        skipheader: bool,
        /// Chromosome sizes TSV (optional; used when input is .fragments.bed.gz)
        #[arg(long = "chrom-sizes")]
        chrom_sizes: Option<PathBuf>,
        /// Include non-canonical chromosomes
        #[arg(long = "include-special-chroms", default_value_t = false)]
        include_special_chroms: bool,
    },

    /// Score an existing BED file using LanceOtron's CNN and a coverage track
    #[command(name = "scoreBed", alias = "score-bed")]
    ScoreBed {
        /// Coverage bigWig (.bw) or fragments (.fragments.bed.gz) file
        file: PathBuf,
        /// BED file of regions to score
        #[arg(short = 'b', long = "bed")]
        bed: PathBuf,
        /// Output folder
        #[arg(short = 'f', long = "folder", default_value = "./")]
        folder: PathBuf,
        /// Explicit output file path
        #[arg(short = 'o', long = "output")]
        output: Option<PathBuf>,
        /// Skip writing header line
        #[arg(long = "skipheader", default_value_t = false)]
        skipheader: bool,
        /// Chromosome sizes TSV (optional; used when input is .fragments.bed.gz)
        #[arg(long = "chrom-sizes")]
        chrom_sizes: Option<PathBuf>,
    },
}

fn main() {
    // Prevent macOS Accelerate internal GCD oversubscription when Rayon dispatches
    // batches across P-core AMX units (must run before any BLAS or thread-pool init).
    #[cfg(target_os = "macos")]
    if std::env::var_os("VECLIB_MAXIMUM_THREADS").is_none() {
        std::env::set_var("VECLIB_MAXIMUM_THREADS", "1");
    }

    if let Err(e) = real_main() {
        eprintln!("[lanceotron-rs] error: {e}");
        std::process::exit(1);
    }
}

fn real_main() -> lanceotron_rs::Result<()> {
    let t0 = Instant::now();
    let cli = Cli::parse();

    if cli.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .build_global();
        set_blas_threads(cli.threads);
    }

    let weights = match cli.weights {
        Some(ref p) => ModelWeights::load_file(p)?,
        None => ModelWeights::load_embedded()?,
    };
    let engine = CnnEngine::new(&weights, cli.cpu, cli.batch_size, cli.fp16);
    let bs = engine.batch_size();

    eprintln!(
        "[lanceotron-rs] backend={} batch_size={} threads={}",
        engine.label(),
        bs,
        rayon::current_num_threads()
    );

    let summary = match cli.command {
        Commands::CallPeaks {
            file,
            cutoff,
            format,
            threshold,
            window,
            folder,
            output,
            skipheader,
            chrom_sizes,
            include_special_chroms,
        } => {
            let fmt = match format.to_ascii_lowercase().as_str() {
                "web" => OutputFormat::Web,
                "bed" => OutputFormat::Bed,
                other => {
                    return Err(lanceotron_rs::LtronError::InvalidInput(format!(
                        "unsupported --format '{other}' (expected 'web' or 'bed')"
                    )));
                }
            };
            run_call_peaks(
                &CallPeaksOpts {
                    file,
                    cutoff,
                    format: fmt,
                    threshold,
                    window,
                    folder,
                    output,
                    skip_header: skipheader,
                    batch_size: bs,
                    chrom_sizes,
                    include_special_chroms,
                },
                &weights,
                &engine,
            )?
        }
        Commands::CallPeaksInput {
            file,
            input,
            cutoff,
            threshold,
            window,
            folder,
            output,
            skipheader,
            chrom_sizes,
            include_special_chroms,
        } => run_call_peaks_with_input(
            &CallPeaksInputOpts {
                file,
                input,
                cutoff,
                threshold,
                window,
                folder,
                output,
                skip_header: skipheader,
                batch_size: bs,
                chrom_sizes,
                include_special_chroms,
            },
            &weights,
            &engine,
        )?,
        Commands::ScoreBed {
            file,
            bed,
            folder,
            output,
            skipheader,
            chrom_sizes,
        } => run_score_bed(
            &ScoreBedOpts {
                file,
                bed,
                folder,
                output,
                skip_header: skipheader,
                batch_size: bs,
                chrom_sizes,
            },
            &weights,
            &engine,
        )?,
    };

    eprintln!(
        "[lanceotron-rs] done in {:.3}s: chroms={} candidates={} reported={} -> {}",
        t0.elapsed().as_secs_f64(),
        summary.chroms_processed,
        summary.total_candidates,
        summary.total_reported,
        summary.output_path.display()
    );
    Ok(())
}
