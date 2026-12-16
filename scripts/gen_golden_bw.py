#!/usr/bin/env python3
"""Generate tiny synthetic BigWig fixtures (signal + input) and exact upstream
LanceOtron v1.2.7 outputs for end-to-end Rust parity verification.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pathlib
import numpy as np
import pyBigWig
import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

from lanceotron.modules import find_and_score_peaks, call_peaks_with_input, score_bed


def write_bw(path: pathlib.Path, chrom_len: int, cov: np.ndarray) -> None:
    """Write a compressed UCSC BigWig using RLE bedGraph intervals."""
    bw = pyBigWig.open(str(path), "w")
    bw.addHeader([("chr1", chrom_len)])
    # Run-length encode non-zero (and zero) contiguous runs
    changes = np.flatnonzero(cov[1:] != cov[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [chrom_len]))
    vals = cov[starts].astype(np.float64)
    # Keep non-zero intervals only (tests sparse BigWig exact_chrom_mean!)
    mask = vals > 0
    bw.addEntries(
        ["chr1"] * int(mask.sum()),
        starts[mask].tolist(),
        ends=ends[mask].tolist(),
        values=vals[mask].tolist(),
    )
    bw.close()


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    fix_dir = repo_root / "tests" / "fixtures" / "e2e"
    fix_dir.mkdir(parents=True, exist_ok=True)

    chrom_len = 260_000
    xs = np.arange(chrom_len, dtype=np.float64)
    rng = np.random.default_rng(42)

    # Sparse background coverage + 3 peaks (interior sharp, broad >2kb triggering dynamic split, near-edge)
    cov = np.zeros(chrom_len, dtype=np.float32)
    # Sparse 1-bp background blocks
    for pos in range(500, chrom_len - 500, 400):
        cov[pos : pos + 120] = float(rng.integers(1, 3))

    # Peak 1: sharp peak at 130,000 (fully interior, +/- 100kb in bounds)
    p1 = np.round(45.0 * np.exp(-0.5 * ((xs - 130_000.0) / 140.0) ** 2)).astype(np.float32)
    cov = np.maximum(cov, p1)

    # Peak 2: broad peak > 2kb centered at 150,000 (tests recursive dynamic threshold splitting!)
    p2 = np.round(35.0 * np.exp(-0.5 * ((xs - 150_000.0) / 950.0) ** 2)).astype(np.float32)
    cov = np.maximum(cov, p2)

    # Peak 3: near-edge peak at 25,000 (tests mid < 100kb edge-case wide lambdas!)
    p3 = np.round(30.0 * np.exp(-0.5 * ((xs - 25_000.0) / 120.0) ** 2)).astype(np.float32)
    cov = np.maximum(cov, p3)

    # Control input BigWig (uniform low coverage + mild bump at Peak 2)
    ctrl = np.zeros(chrom_len, dtype=np.float32)
    for pos in range(0, chrom_len, 200):
        ctrl[pos : pos + 180] = 2.0
    ctrl[149_000:151_000] = 10.0

    sig_bw = fix_dir / "synth_sig.bw"
    ctrl_bw = fix_dir / "synth_ctrl.bw"
    write_bw(sig_bw, chrom_len, cov)
    write_bw(ctrl_bw, chrom_len, ctrl)

    # Run upstream callPeaks
    out_cp = fix_dir / "upstream_callPeaks"
    find_and_score_peaks(str(sig_bw), cutoff=0.0, format="web", threshold=4, window=400, folder=str(out_cp))

    # Run upstream callPeaksInput
    out_cpi = fix_dir / "upstream_callPeaksInput"
    call_peaks_with_input(str(sig_bw), str(ctrl_bw), threshold=4, window=400, folder=str(out_cpi))

    # Run upstream scoreBed on 3 custom regions
    bed_path = fix_dir / "regions.bed"
    bed_path.write_text("chr1\t24700\t25300\nchr1\t129700\t130300\nchr1\t149500\t150500\n")
    out_sb = fix_dir / "upstream_scoreBed"
    score_bed(str(sig_bw), str(bed_path), folder=str(out_sb))

    print("Generated synthetic BigWig fixtures and upstream reference outputs in", fix_dir)


if __name__ == "__main__":
    main()
