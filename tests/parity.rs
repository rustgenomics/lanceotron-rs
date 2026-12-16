//! Exact numerical parity tests against TensorFlow LanceOtron v5_03 golden vectors
//! and synthetic end-to-end fragment/BigWig pipelines.

use lanceotron_rs::model::{score_peaks, CnnEngine};
use lanceotron_rs::peaks::{DEEP_FEATURES, WIDE_FEATURES};
use lanceotron_rs::pipeline::{
    run_call_peaks, run_call_peaks_with_input, run_score_bed, CallPeaksInputOpts, CallPeaksOpts,
    OutputFormat, ScoreBedOpts,
};
use lanceotron_rs::weights::ModelWeights;
use std::io::Write;
use std::path::{Path, PathBuf};

#[test]
fn test_cnn_exact_parity_against_tensorflow_golden() {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/golden_model.bin");
    let bytes = std::fs::read(&fixture_path).expect("missing golden_model.bin fixture");

    let n = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
    assert_eq!(n, 4);

    let mut off = 4;
    let read_f64s = |bytes: &[u8], off: &mut usize, cnt: usize| -> Vec<f64> {
        let end = *off + cnt * 8;
        let v: Vec<f64> = bytes[*off..end]
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        *off = end;
        v
    };
    let read_f32s = |bytes: &[u8], off: &mut usize, cnt: usize| -> Vec<f32> {
        let end = *off + cnt * 4;
        let v: Vec<f32> = bytes[*off..end]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        *off = end;
        v
    };

    let x_deep: Vec<f32> = read_f64s(&bytes, &mut off, n * DEEP_FEATURES)
        .into_iter()
        .map(|v| v as f32)
        .collect();
    let x_wide = read_f64s(&bytes, &mut off, n * WIDE_FEATURES);
    let exp_overall = read_f32s(&bytes, &mut off, n);
    let exp_shape = read_f32s(&bytes, &mut off, n);
    let exp_pvalue = read_f32s(&bytes, &mut off, n);
    assert_eq!(off, bytes.len());

    let weights = ModelWeights::load_embedded().expect("load embedded weights");

    // Test CPU backend across batch sizes (proves zero cross-peak leakage in 6-GEMM Conv1D)
    for &bs in &[1usize, 2, 4] {
        let preds = score_peaks(&weights, &x_wide, &x_deep, bs);
        assert_eq!(preds.len(), n);
        for i in 0..n {
            let d_ov = (preds[i].overall - exp_overall[i]).abs();
            let d_sh = (preds[i].shape - exp_shape[i]).abs();
            let d_pv = (preds[i].enrichment - exp_pvalue[i]).abs();
            assert!(
                d_ov < 1e-4 && d_sh < 1e-4 && d_pv < 1e-4,
                "CPU batch_size={bs} case {i} mismatch: got ({:.6}, {:.6}, {:.6}) vs TF ({:.6}, {:.6}, {:.6})",
                preds[i].overall,
                preds[i].shape,
                preds[i].enrichment,
                exp_overall[i],
                exp_shape[i],
                exp_pvalue[i]
            );
        }
    }

    // Test default engine (Metal GPU on macOS, including partial-batch padding when bs > n!)
    let engine = CnnEngine::new(&weights, false, Some(8), false);
    let preds = engine.score_peaks(&weights, &x_wide, &x_deep);
    assert_eq!(preds.len(), n);
    for i in 0..n {
        let d_ov = (preds[i].overall - exp_overall[i]).abs();
        let d_sh = (preds[i].shape - exp_shape[i]).abs();
        let d_pv = (preds[i].enrichment - exp_pvalue[i]).abs();
        assert!(
            d_ov < 1e-4 && d_sh < 1e-4 && d_pv < 1e-4,
            "Engine ({}) case {i} mismatch: got ({:.6}, {:.6}, {:.6}) vs TF ({:.6}, {:.6}, {:.6})",
            engine.label(),
            preds[i].overall,
            preds[i].shape,
            preds[i].enrichment,
            exp_overall[i],
            exp_shape[i],
            exp_pvalue[i]
        );
    }
}

#[test]
fn test_direct_fragments_bed_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let frag_path = dir.path().join("sample.fragments.bed");
    let cs_path = dir.path().join("chrom.sizes");
    {
        let mut f = std::fs::File::create(&cs_path).unwrap();
        writeln!(f, "chr1\t250000").unwrap();
    }
    {
        let mut f = std::fs::File::create(&frag_path).unwrap();
        // Low uniform background across chr1
        for pos in (0..249_000).step_by(500) {
            writeln!(f, "chr1\t{pos}\t{}", pos + 150).unwrap();
        }
        // Sharp enriched ATAC-like peak around 125,000 bp (40 overlapping fragments)
        for k in 0..40 {
            let s = 124_800 + (k % 10) * 15;
            let e = s + 220;
            writeln!(f, "chr1\t{s}\t{e}").unwrap();
        }
    }

    let weights = ModelWeights::load_embedded().unwrap();
    let engine = CnnEngine::new(&weights, false, Some(16), false);
    let summary = run_call_peaks(
        &CallPeaksOpts {
            file: frag_path,
            cutoff: 0.0,
            format: OutputFormat::Web,
            threshold: 4.0,
            window: 400,
            folder: dir.path().to_path_buf(),
            output: None,
            skip_header: false,
            batch_size: 16,
            chrom_sizes: Some(cs_path),
            include_special_chroms: false,
        },
        &weights,
        &engine,
    )
    .unwrap();

    assert_eq!(summary.chroms_processed, 1);
    assert!(summary.total_candidates >= 1, "expected at least 1 candidate peak");
    let out = std::fs::read_to_string(&summary.output_path).unwrap();
    let lines: Vec<&str> = out.lines().collect();
    assert!(lines.len() >= 2);
    assert!(lines[0].starts_with("chrom\tstart\tend\toverall_peak_score\t"));
    // Check peak is centered near 125,000
    let cols: Vec<&str> = lines[1].split('\t').collect();
    assert_eq!(cols.len(), 19);
    let start: u32 = cols[1].parse().unwrap();
    let end: u32 = cols[2].parse().unwrap();
    assert!(start >= 124_500 && end <= 125_500, "unexpected peak coords {start}..{end}");
}

fn assert_tsv_parity(actual_path: &Path, expected_path: &Path, tol: f64) {
    let actual = std::fs::read_to_string(actual_path).expect("read actual output");
    let expected = std::fs::read_to_string(expected_path).expect("read expected output");
    let a_lines: Vec<&str> = actual.lines().collect();
    let e_lines: Vec<&str> = expected.lines().collect();
    assert_eq!(
        a_lines.len(),
        e_lines.len(),
        "line count mismatch:\nACTUAL:\n{actual}\nEXPECTED:\n{expected}"
    );
    assert_eq!(a_lines[0], e_lines[0], "header mismatch");

    for (row_idx, (al, el)) in a_lines[1..].iter().zip(e_lines[1..].iter()).enumerate() {
        let ac: Vec<&str> = al.split('\t').collect();
        let ec: Vec<&str> = el.split('\t').collect();
        assert_eq!(ac.len(), ec.len(), "col count mismatch on row {row_idx}");
        // Chrom, start, end exact match
        assert_eq!(ac[0], ec[0], "chrom mismatch row {row_idx}");
        assert_eq!(ac[1], ec[1], "start mismatch row {row_idx}");
        assert_eq!(ac[2], ec[2], "end mismatch row {row_idx}");
        // Numeric columns exact (int) or within tol (float)
        for col in 3..ac.len() {
            let av: f64 = ac[col].parse().unwrap_or_else(|_| panic!("bad float {}", ac[col]));
            let ev: f64 = ec[col].parse().unwrap_or_else(|_| panic!("bad float {}", ec[col]));
            assert!(
                (av - ev).abs() <= tol,
                "row {row_idx} col {col} mismatch: actual={av} vs expected={ev} (diff={})",
                (av - ev).abs()
            );
        }
    }
}

#[test]
fn test_e2e_call_peaks_bigwig_parity_vs_upstream() {
    let e2e_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/e2e");
    let dir = tempfile::tempdir().unwrap();
    let weights = ModelWeights::load_embedded().unwrap();
    let engine = CnnEngine::new(&weights, false, Some(16), false);

    let summary = run_call_peaks(
        &CallPeaksOpts {
            file: e2e_dir.join("synth_sig.bw"),
            cutoff: 0.0,
            format: OutputFormat::Web,
            threshold: 4.0,
            window: 400,
            folder: dir.path().to_path_buf(),
            output: None,
            skip_header: false,
            batch_size: 16,
            chrom_sizes: None,
            include_special_chroms: false,
        },
        &weights,
        &engine,
    )
    .unwrap();

    assert_tsv_parity(
        &summary.output_path,
        &e2e_dir.join("upstream_callPeaks/synth_sig_L-tron.bed"),
        1e-4,
    );
}

#[test]
fn test_e2e_call_peaks_input_bigwig_parity_vs_upstream() {
    let e2e_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/e2e");
    let dir = tempfile::tempdir().unwrap();
    let weights = ModelWeights::load_embedded().unwrap();
    let engine = CnnEngine::new(&weights, false, Some(16), false);

    let summary = run_call_peaks_with_input(
        &CallPeaksInputOpts {
            file: e2e_dir.join("synth_sig.bw"),
            input: e2e_dir.join("synth_ctrl.bw"),
            cutoff: f64::NEG_INFINITY,
            threshold: 4.0,
            window: 400,
            folder: dir.path().to_path_buf(),
            output: None,
            skip_header: false,
            batch_size: 16,
            chrom_sizes: None,
            include_special_chroms: false,
        },
        &weights,
        &engine,
    )
    .unwrap();

    assert_tsv_parity(
        &summary.output_path,
        &e2e_dir.join("upstream_callPeaksInput/synth_sig_L-tron.bed"),
        1e-4,
    );
}

#[test]
fn test_e2e_score_bed_bigwig_parity_vs_upstream() {
    let e2e_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/e2e");
    let dir = tempfile::tempdir().unwrap();
    let weights = ModelWeights::load_embedded().unwrap();
    let engine = CnnEngine::new(&weights, false, Some(16), false);

    let summary = run_score_bed(
        &ScoreBedOpts {
            file: e2e_dir.join("synth_sig.bw"),
            bed: e2e_dir.join("regions.bed"),
            folder: dir.path().to_path_buf(),
            output: None,
            skip_header: false,
            batch_size: 16,
            chrom_sizes: None,
        },
        &weights,
        &engine,
    )
    .unwrap();

    assert_tsv_parity(
        &summary.output_path,
        &e2e_dir.join("upstream_scoreBed/synth_sig_L-tron.bed"),
        1e-4,
    );
}
