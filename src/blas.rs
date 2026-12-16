//! High-throughput SGEMM backend:
//! - macOS (default): links Apple's `Accelerate.framework` (`cblas_sgemm`) which
//!   dispatches directly onto Apple Silicon AMX matrix coprocessors (multi-TFLOP/s,
//!   zero external crates).
//! - Linux (`--features openblas`): links system OpenBLAS `cblas_sgemm`.
//! - Portable fallback (`--features portable-gemm` or non-macOS without `openblas`):
//!   cache-blocked register-tiled pure-Rust SGEMM that auto-vectorizes cleanly to NEON/AVX2.

#[cfg(all(target_os = "macos", not(feature = "portable-gemm")))]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(all(not(target_os = "macos"), feature = "openblas", not(feature = "portable-gemm")))]
#[link(name = "openblas")]
extern "C" {
    fn openblas_set_num_threads(num_threads: i32);
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

/// Propagate `--threads` to the underlying BLAS backend when supported (OpenBLAS).
pub fn set_blas_threads(num_threads: usize) {
    #[cfg(all(not(target_os = "macos"), feature = "openblas", not(feature = "portable-gemm")))]
    {
        if num_threads > 0 {
            let n = num_threads.min(i32::MAX as usize) as i32;
            // Safety: OpenBLAS thread-count setter accepts any positive i32.
            unsafe {
                openblas_set_num_threads(n);
            }
        }
    }
    #[cfg(not(all(not(target_os = "macos"), feature = "openblas", not(feature = "portable-gemm"))))]
    {
        let _ = num_threads;
    }
}

/// Returns the active SGEMM backend name for diagnostics.
pub fn backend_name() -> &'static str {
    #[cfg(all(target_os = "macos", not(feature = "portable-gemm")))]
    {
        "Apple Accelerate (AMX cblas_sgemm)"
    }
    #[cfg(all(not(target_os = "macos"), feature = "openblas", not(feature = "portable-gemm")))]
    {
        "OpenBLAS (cblas_sgemm)"
    }
    #[cfg(any(
        feature = "portable-gemm",
        all(not(target_os = "macos"), not(feature = "openblas"))
    ))]
    {
        "Portable Rust tiled SGEMM"
    }
}

/// Computes `C = alpha * A * B + beta * C` in row-major order.
/// - `A`: `(m, k)` with row stride `lda >= k`
/// - `B`: `(k, n)` with row stride `ldb >= n`
/// - `C`: `(m, n)` with row stride `ldc >= n`
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn sgemm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(lda >= k && ldb >= n && ldc >= n);
    assert!(
        m <= i32::MAX as usize
            && n <= i32::MAX as usize
            && k <= i32::MAX as usize
            && lda <= i32::MAX as usize
            && ldb <= i32::MAX as usize
            && ldc <= i32::MAX as usize
    );
    assert!(a.len() >= (m - 1) * lda + k);
    assert!(b.len() >= (k.saturating_sub(1)) * ldb + n || k == 0);
    assert!(c.len() >= (m - 1) * ldc + n);

    #[cfg(any(
        all(target_os = "macos", not(feature = "portable-gemm")),
        all(not(target_os = "macos"), feature = "openblas", not(feature = "portable-gemm"))
    ))]
    {
        const CBLAS_ROW_MAJOR: i32 = 101;
        const CBLAS_NO_TRANS: i32 = 111;
        // Safety: slice lengths and strides are bounds-checked above.
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                m as i32,
                n as i32,
                k as i32,
                alpha,
                a.as_ptr(),
                lda as i32,
                b.as_ptr(),
                ldb as i32,
                beta,
                c.as_mut_ptr(),
                ldc as i32,
            );
        }
    }

    #[cfg(any(
        feature = "portable-gemm",
        all(not(target_os = "macos"), not(feature = "openblas"))
    ))]
    {
        sgemm_portable(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
}

/// Cache-blocked, SIMD-friendly portable SGEMM (`C = alpha * A * B + beta * C`).
#[allow(dead_code, clippy::too_many_arguments)]
pub fn sgemm_portable(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    beta: f32,
    c: &mut [f32],
    ldc: usize,
) {
    if beta == 0.0 {
        for i in 0..m {
            c[i * ldc..i * ldc + n].fill(0.0);
        }
    } else if beta != 1.0 {
        for i in 0..m {
            for v in &mut c[i * ldc..i * ldc + n] {
                *v *= beta;
            }
        }
    }

    const MC: usize = 64;
    const KC: usize = 64;

    let mut i0 = 0;
    while i0 < m {
        let i_end = (i0 + MC).min(m);
        let mut p0 = 0;
        while p0 < k {
            let p_end = (p0 + KC).min(k);
            for i in i0..i_end {
                let c_row = &mut c[i * ldc..i * ldc + n];
                let a_row = &a[i * lda..i * lda + k];
                for p in p0..p_end {
                    let av = alpha * a_row[p];
                    let b_row = &b[p * ldb..p * ldb + n];
                    for j in 0..n {
                        c_row[j] += av * b_row[j];
                    }
                }
            }
            p0 = p_end;
        }
        i0 = i_end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sgemm_matches_portable() {
        let (m, n, k) = (17, 23, 19);
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 13) % 29) as f32 * 0.1 - 1.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i * 7) % 31) as f32 * 0.1 - 1.5).collect();
        let mut c1: Vec<f32> = (0..m * n).map(|i| (i % 5) as f32).collect();
        let mut c2 = c1.clone();

        sgemm(m, n, k, 1.0, &a, k, &b, n, 1.0, &mut c1, n);
        sgemm_portable(m, n, k, 1.0, &a, k, &b, n, 1.0, &mut c2, n);

        for (x, y) in c1.iter().zip(c2.iter()) {
            assert!((x - y).abs() < 1e-4, "sgemm mismatch: {x} vs {y}");
        }
    }
}
