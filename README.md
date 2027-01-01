# lanceotron-rs

[![CI](https://github.com/rustgenomics/lanceotron-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/rustgenomics/lanceotron-rs/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25722246.svg)](https://doi.org/10.5281/zenodo.25722246)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

High-performance pure-Rust implementation of [LanceOtron](https://github.com/LHentges/lanceotron) chromatin peak calling (`callPeaks`, `callPeaksInput`, `scoreBed`) using the exact pretrained `v5_03` Wide & Deep 1D CNN weights and scalers embedded in a single standalone binary.

## Benchmarks (`SRR34501058.bw` — 24 human chromosomes, 164,301 candidate peaks, Apple M4 Max)

| Implementation | Backend | Wall Time | vs. CPU `lanceotron` | vs. GPU `lanceotron` | CPU Time (`user+sys`) | Peak RSS | Exact Coords & Summits | `> 0.5` Jaccard |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard `lanceotron` v1.2.7 | TensorFlow 2.15 CPU | `239.17 s` | `1.0×` | — | `1,549.7 s` | `11.12 GB` | baseline | baseline (`68,853`) |
| Standard `lanceotron` v1.2.7 | TF 2.15 + `tensorflow-metal` GPU | `172.90 s` | `1.4×` | `1.0×` | `158.9 s` | `11.08 GB` | baseline | baseline (`68,853`) |
| **`lanceotron-rs --cpu`** | Apple Accelerate AMX (CPU-only) | **`45.73 s`** | **`5.2×`** | `3.8×` | `571.9 s` | **`4.33 GB`** | **100.0000%** | **`1.000000`** |
| **`lanceotron-rs` (default)** | **Apple Metal GPU (`MPSGraph` FP32, pipelined)** | **`15.09 s`** | **`15.8×`** | **`11.5×`** | **`12.9 s`** | **`4.62 GB`** | **100.0000%** | **`1.000000`** |

- **Exact parity across all 164,301 peaks:** `164,301 / 164,301` exact `(chrom, start, end)` and summit positions, max `|overall_peak_score|` difference `1.09 × 10⁻⁵` (Metal FP32) / `4.50 × 10⁻⁶` (CPU AMX), max wide Poisson p-value difference `3.16 × 10⁻⁸`, and **`68,853 / 68,853` (`1.000000` Jaccard)** at `overall_peak_score > 0.5`.

## Key Optimizations vs. Upstream Python/TensorFlow (`lanceotron` v1.2.7)

1. **Zero-copy parallel UCSC BigWig v4 reader** (`src/bigwig.rs`): memory-maps the BigWig, decompresses R-tree blocks in parallel across cores with pure-Rust SIMD `zlib-rs`, and decodes each chromosome once in `f32` (`0.94 s` across all 24 human chromosomes).
2. **$O(N)$ streaming prefix-sum smoothing + $O(1)$ multi-scale wide features** (`src/peaks.rs`): builds a single `f64` prefix sum per chromosome to evaluate the 400 bp candidate-finding window with zero extra array allocation and computes all 10 wide background windows (`20 kb..200 kb`) in $O(1)$ per peak instead of scanning `1.1M` elements per peak.
3. **Apple Metal GPU (`MPSGraphExecutable`) + CPU/AMX & Portable Backends** (`src/metal_cnn.m`, `src/metal.rs`, `src/model.rs`, `src/blas.rs`):
   - All 8 `BatchNormalization` layers are algebraically folded into the preceding `Conv1D`/`Dense` weights in the embedded `1.59 MB` `LWT1` weight file (`weights/lanceotron_v5_03.lwt`).
   - **macOS default (Apple Silicon Metal GPU):** compiles the full Wide & Deep CNN once into a native `MPSGraphExecutable` (exact FP32 by default, optional `--fp16`), runs double-buffered async GPU batches over unified memory, and pipelines CPU chromosome decoding/feature extraction with GPU CNN scoring.
   - **CPU fallback (`--cpu` or Linux):** zero-`im2col` 6-GEMM Conv1D using Rayon-parallel Apple `Accelerate.framework` AMX (`VECLIB_MAXIMUM_THREADS=1`), optional `--features openblas` on Linux, or a cache-tiled portable Rust SGEMM (`--features portable-gemm`).
4. **Direct `.fragments.bed.gz` support** (`src/fragments.rs`): pass `.fragments.bed.gz` directly without writing/reading an intermediate BigWig.

## Installation

```bash
# Install from crates.io (macOS uses Metal GPU + Accelerate automatically)
cargo install lanceotron-rs

# On Linux with system OpenBLAS (`libopenblas-dev`) for peak CPU GEMM speed:
cargo install lanceotron-rs --features openblas
```

## Usage

```bash
# Drop-in replacement for `lanceotron callPeaks`
lanceotron-rs callPeaks sample.bw -c 0.5 -f out/

# Force CPU/AMX backend (or on Linux)
lanceotron-rs callPeaks sample.bw --cpu -c 0.5 -f out/

# Direct from fragments (no BigWig round-trip)
lanceotron-rs callPeaks sample.fragments.bed.gz --chrom-sizes hg38.chrom.sizes -c 0.5 -f out/

# With control input BigWig
lanceotron-rs callPeaksInput chip.bw -i input.bw -f out/

# Score existing BED regions
lanceotron-rs scoreBed sample.bw -b peaks.bed -f out/
```

## Citation & License

`lanceotron-rs` is a clean-room Rust re-implementation of [LanceOtron](https://github.com/LHentges/lanceotron) embedding a BatchNorm-folded conversion of the pretrained `v5_03` weights and scalers from LanceOtron v1.2.7. If you use `lanceotron-rs` in published work, please cite the original LanceOtron paper:

> Hentges, L. D., Sergeant, M. J., Cole, C. B., Downes, D. J., Hughes, J. R., & Taylor, S. (2022). **LanceOtron: a deep learning peak caller for genome sequencing experiments.** *Bioinformatics*, 38(18), 4255–4263. https://doi.org/10.1093/bioinformatics/btac525

Licensed under **GPL-3.0-or-later** (matching upstream LanceOtron). See [LICENSE](LICENSE).
