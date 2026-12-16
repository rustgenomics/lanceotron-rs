#!/usr/bin/env python3
"""Export LanceOtron v5_03 Keras weights & StandardScalers into BN-folded LWT1 format
and generate tiny golden inference vectors for Rust numerical parity tests.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pathlib
import pickle
import struct
import zlib
import numpy as np
import pkg_resources
import tensorflow as tf

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

from lanceotron.utils import build_model


def fold_bn(w: np.ndarray, b: np.ndarray, bn_layer) -> tuple[np.ndarray, np.ndarray]:
    """Fold Keras BatchNormalization into preceding Conv1D or Dense weights."""
    gamma, beta, moving_mean, moving_var = bn_layer.get_weights()
    eps = float(bn_layer.epsilon)
    scale = (gamma / np.sqrt(moving_var + eps)).astype(np.float64)
    w_f = (w.astype(np.float64) * scale).astype(np.float32)
    b_f = ((b.astype(np.float64) - moving_mean.astype(np.float64)) * scale + beta.astype(np.float64)).astype(np.float32)
    return np.ascontiguousarray(w_f, dtype="<f4"), np.ascontiguousarray(b_f, dtype="<f4")


def main() -> None:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    weights_dir = repo_root / "weights"
    fixtures_dir = repo_root / "tests" / "fixtures"
    weights_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    model = build_model()
    print("Model layers:")
    for idx, layer in enumerate(model.layers):
        extra = ""
        if hasattr(layer, "alpha"):
            extra = f" alpha={layer.alpha}"
        elif hasattr(layer, "negative_slope"):
            extra = f" negative_slope={layer.negative_slope}"
        elif hasattr(layer, "epsilon"):
            extra = f" epsilon={layer.epsilon}"
        elif hasattr(layer, "padding"):
            extra = f" padding={layer.padding}"
        print(f"  [{idx:02d}] {layer.__class__.__name__:20s} name={layer.name:28s} out={layer.output_shape}{extra}")

    # Collect layers by type in exact forward order
    convs = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv1D)]
    bns = [l for l in model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    lrelus = [l for l in model.layers if isinstance(l, tf.keras.layers.LeakyReLU)]
    denses = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]

    assert len(convs) == 5, f"expected 5 Conv1D layers, got {len(convs)}"
    assert len(bns) == 8, f"expected 8 BatchNorm layers, got {len(bns)}"
    assert len(lrelus) == 8, f"expected 8 LeakyReLU layers, got {len(lrelus)}"
    assert len(denses) == 6, f"expected 6 Dense layers, got {len(denses)}"

    alphas = [float(getattr(l, "alpha", getattr(l, "negative_slope", 0.3))) for l in lrelus]
    assert all(abs(a - alphas[0]) < 1e-7 for a in alphas), f"mismatched alphas: {alphas}"
    leaky_alpha = float(alphas[0])
    print(f"Verified uniform LeakyReLU alpha = {leaky_alpha}")

    # Select every layer explicitly by name to avoid topological index fragility
    by_name = {l.name: l for l in model.layers}
    conv_pairs = [
        (by_name["conv1d"], by_name["batch_normalization"]),
        (by_name["conv1d_1"], by_name["batch_normalization_1"]),
        (by_name["conv1d_2"], by_name["batch_normalization_2"]),
        (by_name["conv1d_3"], by_name["batch_normalization_3"]),
        (by_name["conv1d_4"], by_name["batch_normalization_4"]),
    ]
    deep_dense = by_name["dense"]
    deep_dense_bn = by_name["batch_normalization_5"]
    shape_head = by_name["shape_classification"]
    pvalue_head = by_name["pvalue_classification"]
    wd_dense1 = by_name["dense_1"]
    wd_dense1_bn = by_name["batch_normalization_6"]
    wd_dense2 = by_name["dense_2"]
    wd_dense2_bn = by_name["batch_normalization_7"]
    overall_head = by_name["overall_classification"]

    assert deep_dense.get_weights()[0].shape == (120, 10)
    assert shape_head.get_weights()[0].shape == (1250, 2)
    assert pvalue_head.get_weights()[0].shape == (12, 2)
    assert wd_dense1.get_weights()[0].shape == (1264, 70)
    assert wd_dense2.get_weights()[0].shape == (70, 70)
    assert overall_head.get_weights()[0].shape == (70, 2)

    # Fold BN into Conv1..5, deep_dense, wd_dense1, wd_dense2
    folded_convs = []
    for i, (conv, bn) in enumerate(conv_pairs):
        w, b = conv.get_weights()
        wf, bf = fold_bn(w, b, bn)
        folded_convs.append((wf, bf))
        print(f"  conv{i+1}: w={wf.shape}, b={bf.shape}")

    dd_w, dd_b = fold_bn(*deep_dense.get_weights(), deep_dense_bn)
    sh_w, sh_b = [np.ascontiguousarray(x, dtype="<f4") for x in shape_head.get_weights()]
    pv_w, pv_b = [np.ascontiguousarray(x, dtype="<f4") for x in pvalue_head.get_weights()]
    wd1_w, wd1_b = fold_bn(*wd_dense1.get_weights(), wd_dense1_bn)
    wd2_w, wd2_b = fold_bn(*wd_dense2.get_weights(), wd_dense2_bn)
    ov_w, ov_b = [np.ascontiguousarray(x, dtype="<f4") for x in overall_head.get_weights()]

    # Load StandardScalers
    wide_path = pkg_resources.resource_filename("lanceotron.static", "standard_scaler_wide_v5_03.p")
    deep_path = pkg_resources.resource_filename("lanceotron.static", "standard_scaler_deep_v5_03.p")
    with open(wide_path, "rb") as f:
        scaler_wide = pickle.load(f)
    with open(deep_path, "rb") as f:
        scaler_deep = pickle.load(f)

    wide_mean = np.ascontiguousarray(scaler_wide.mean_, dtype="<f8")
    wide_scale = np.ascontiguousarray(scaler_wide.scale_, dtype="<f8")
    deep_mean = np.ascontiguousarray(scaler_deep.mean_, dtype="<f8")
    deep_scale = np.ascontiguousarray(scaler_deep.scale_, dtype="<f8")
    assert wide_mean.shape == (12,) and wide_scale.shape == (12,)
    assert deep_mean.shape == (2000,) and deep_scale.shape == (2000,)

    # Serialize payload
    chunks = [
        wide_mean.tobytes(),
        wide_scale.tobytes(),
        deep_mean.tobytes(),
        deep_scale.tobytes(),
    ]
    for wf, bf in folded_convs:
        chunks.append(wf.tobytes())
        chunks.append(bf.tobytes())
    for arr in (dd_w, dd_b, sh_w, sh_b, pv_w, pv_b, wd1_w, wd1_b, wd2_w, wd2_b, ov_w, ov_b):
        chunks.append(arr.tobytes())

    payload = b"".join(chunks)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack("<4sIfI", b"LWT1", 1, leaky_alpha, crc)

    out_lwt = weights_dir / "lanceotron_v5_03.lwt"
    out_lwt.write_bytes(header + payload)
    print(f"Wrote {out_lwt} ({len(header) + len(payload):,} bytes, crc32=0x{crc:08x})")

    # Generate 4 diverse golden test cases (raw X_deep, raw X_wide -> scaled -> TF outputs)
    rng = np.random.default_rng(20261215)
    n_cases = 4
    x_deep_raw = np.zeros((n_cases, 2000), dtype=np.float64)
    # Case 0: sharp Gaussian peak in center
    xs = np.arange(2000, dtype=np.float64)
    x_deep_raw[0] = 50.0 * np.exp(-0.5 * ((xs - 1000.0) / 120.0) ** 2) + 0.5
    # Case 1: flat low noise
    x_deep_raw[1] = np.abs(rng.normal(1.0, 0.3, size=2000))
    # Case 2: bimodal shoulder peak
    x_deep_raw[2] = (
        30.0 * np.exp(-0.5 * ((xs - 800.0) / 90.0) ** 2)
        + 45.0 * np.exp(-0.5 * ((xs - 1200.0) / 150.0) ** 2)
    )
    # Case 3: constant zero (edge case for per-peak StandardScaler std == 0!)
    x_deep_raw[3] = 0.0

    x_wide_raw = np.array(
        [
            [999.0, 80.0, 65.0, 50.0, 45.0, 40.0, 38.0, 35.0, 33.0, 31.0, 30.0, 1.5],
            [2.0, 1.2, 1.1, 1.0, 0.9, 0.8, 0.8, 0.7, 0.7, 0.6, 0.6, 1.5],
            [150.0, 25.0, 22.0, 20.0, 18.0, 17.0, 16.0, 15.0, 14.0, 13.0, 12.0, 0.8],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    from sklearn.preprocessing import StandardScaler
    x_wide_norm = scaler_wide.transform(x_wide_raw)
    x_deep_norm_t = StandardScaler().fit_transform(x_deep_raw.T)
    x_deep_norm = scaler_deep.transform(x_deep_norm_t.T)

    preds = model.predict(
        [np.expand_dims(x_deep_norm, axis=2), np.expand_dims(x_wide_norm, axis=2)],
        verbose=0,
    )
    overall = np.ascontiguousarray(preds[0][:, 0], dtype="<f4")
    shape = np.ascontiguousarray(preds[1][:, 0], dtype="<f4")
    pvalue = np.ascontiguousarray(preds[2][:, 0], dtype="<f4")
    for i in range(n_cases):
        print(f"  golden[{i}]: overall={overall[i]:.6f}, shape={shape[i]:.6f}, pvalue={pvalue[i]:.6f}")

    # Save golden fixture: u32 n_cases, f64[n,2000] x_deep_raw, f64[n,12] x_wide_raw, f32[n] overall, shape, pvalue
    out_golden = fixtures_dir / "golden_model.bin"
    out_golden.write_bytes(
        struct.pack("<I", n_cases)
        + np.ascontiguousarray(x_deep_raw, dtype="<f8").tobytes()
        + np.ascontiguousarray(x_wide_raw, dtype="<f8").tobytes()
        + overall.tobytes()
        + shape.tobytes()
        + pvalue.tobytes()
    )
    print(f"Wrote {out_golden} ({out_golden.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
