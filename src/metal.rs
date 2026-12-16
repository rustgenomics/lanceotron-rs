//! Safe Rust wrapper around the Apple Metal GPU (`MPSGraphExecutable`) CNN backend.

#[cfg(all(target_os = "macos", not(feature = "portable-gemm")))]
mod imp {
    use crate::model::PeakScores;
    use crate::peaks::{DEEP_FEATURES, WIDE_FEATURES};
    use crate::weights::ModelWeights;
    use rayon::prelude::*;
    use std::ffi::{c_char, c_int, c_void, CStr};

    #[repr(C)]
    struct LtronMetalWeights {
        leaky_alpha: f32,
        conv1_w: *const f32,
        conv1_b: *const f32,
        conv2_w: *const f32,
        conv2_b: *const f32,
        conv3_w: *const f32,
        conv3_b: *const f32,
        conv4_w: *const f32,
        conv4_b: *const f32,
        conv5_w: *const f32,
        conv5_b: *const f32,
        deep_dense_w: *const f32,
        deep_dense_b: *const f32,
        shape_w: *const f32,
        shape_b: *const f32,
        pvalue_w: *const f32,
        pvalue_b: *const f32,
        wd1_w: *const f32,
        wd1_b: *const f32,
        wd2_w: *const f32,
        wd2_b: *const f32,
        overall_w: *const f32,
        overall_b: *const f32,
    }

    extern "C" {
        fn ltron_metal_available() -> c_int;
        fn ltron_metal_create(
            w: *const LtronMetalWeights,
            batch_size: u32,
            use_fp16: c_int,
            device_name_out: *mut c_char,
            device_name_cap: usize,
        ) -> *mut c_void;
        fn ltron_metal_submit_async(
            handle: *mut c_void,
            slot: u32,
            deep_in: *const f32,
            wide_in: *const f32,
            valid_count: u32,
        ) -> c_int;
        fn ltron_metal_wait_slot(handle: *mut c_void, slot: u32, scores_out: *mut f32) -> c_int;
        fn ltron_metal_destroy(handle: *mut c_void);
    }

    pub struct MetalCnnEngine {
        handle: *mut c_void,
        batch_size: usize,
        device_name: String,
        use_fp16: bool,
    }

    // Safety: The underlying MPSGraphExecutable + MTLCommandQueue handle is owned
    // exclusively by this struct and only accessed via `&mut self` (or single caller).
    unsafe impl Send for MetalCnnEngine {}

    impl Drop for MetalCnnEngine {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe { ltron_metal_destroy(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }

    impl MetalCnnEngine {
        pub fn is_available() -> bool {
            unsafe { ltron_metal_available() != 0 }
        }

        pub fn try_new(weights: &ModelWeights, batch_size: usize, use_fp16: bool) -> Option<Self> {
            let bs = batch_size.clamp(1, 2048);
            let w_ffi = LtronMetalWeights {
                leaky_alpha: weights.leaky_alpha,
                conv1_w: weights.conv1_w.as_ptr(),
                conv1_b: weights.conv1_b.as_ptr(),
                conv2_w: weights.conv2_w.as_ptr(),
                conv2_b: weights.conv2_b.as_ptr(),
                conv3_w: weights.conv3_w.as_ptr(),
                conv3_b: weights.conv3_b.as_ptr(),
                conv4_w: weights.conv4_w.as_ptr(),
                conv4_b: weights.conv4_b.as_ptr(),
                conv5_w: weights.conv5_w.as_ptr(),
                conv5_b: weights.conv5_b.as_ptr(),
                deep_dense_w: weights.deep_dense_w.as_ptr(),
                deep_dense_b: weights.deep_dense_b.as_ptr(),
                shape_w: weights.shape_w.as_ptr(),
                shape_b: weights.shape_b.as_ptr(),
                pvalue_w: weights.pvalue_w.as_ptr(),
                pvalue_b: weights.pvalue_b.as_ptr(),
                wd1_w: weights.wd1_w.as_ptr(),
                wd1_b: weights.wd1_b.as_ptr(),
                wd2_w: weights.wd2_w.as_ptr(),
                wd2_b: weights.wd2_b.as_ptr(),
                overall_w: weights.overall_w.as_ptr(),
                overall_b: weights.overall_b.as_ptr(),
            };
            let mut name_buf = [0 as c_char; 128];
            let handle = unsafe {
                ltron_metal_create(
                    &w_ffi,
                    bs as u32,
                    if use_fp16 { 1 } else { 0 },
                    name_buf.as_mut_ptr(),
                    name_buf.len(),
                )
            };
            if handle.is_null() {
                return None;
            }
            let device_name = unsafe {
                CStr::from_ptr(name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            };
            Some(Self {
                handle,
                batch_size: bs,
                device_name,
                use_fp16,
            })
        }

        pub fn label(&self) -> String {
            let prec = if self.use_fp16 { "FP16" } else { "FP32" };
            format!("Apple Metal GPU ({}, MPSGraph {prec})", self.device_name)
        }

        pub fn batch_size(&self) -> usize {
            self.batch_size
        }

        pub fn score_peaks(
            &self,
            weights: &ModelWeights,
            x_wide: &[f64],
            x_deep: &[f32],
        ) -> Vec<PeakScores> {
            let n = x_wide.len() / WIDE_FEATURES;
            debug_assert_eq!(x_wide.len(), n * WIDE_FEATURES);
            debug_assert_eq!(x_deep.len(), n * DEEP_FEATURES);
            if n == 0 {
                return Vec::new();
            }

            let bs = self.batch_size;
            let mut deep_norm = vec![0.0_f32; bs * DEEP_FEATURES];
            let mut wide_norm = vec![0.0_f32; bs * WIDE_FEATURES];
            let mut scores_raw = vec![0.0_f32; bs * 3];
            let mut all = vec![
                PeakScores {
                    overall: 0.0,
                    shape: 0.0,
                    enrichment: 0.0,
                };
                n
            ];

            // Double-buffered async pipeline: while slot `prev_slot` runs on Metal GPU,
            // CPU scales & prepares the next batch into slot `cur_slot`.
            let mut prev_meta: Option<(u32, usize, usize)> = None; // (slot, start, count)
            let mut batch_idx: u32 = 0;
            let mut start = 0;

            while start < n {
                let b = (n - start).min(bs);
                let slot = batch_idx & 1;
                let w_src = &x_wide[start * WIDE_FEATURES..(start + b) * WIDE_FEATURES];
                let d_src = &x_deep[start * DEEP_FEATURES..(start + b) * DEEP_FEATURES];

                // Scale batch in parallel on CPU while previous GPU batch is executing
                wide_norm[..b * WIDE_FEATURES]
                    .par_chunks_exact_mut(WIDE_FEATURES)
                    .zip(deep_norm[..b * DEEP_FEATURES].par_chunks_exact_mut(DEEP_FEATURES))
                    .enumerate()
                    .for_each(|(i, (w_out, d_out))| {
                        weights.transform_wide_row(
                            &w_src[i * WIDE_FEATURES..(i + 1) * WIDE_FEATURES],
                            w_out,
                        );
                        weights.transform_deep_row(
                            &d_src[i * DEEP_FEATURES..(i + 1) * DEEP_FEATURES],
                            d_out,
                        );
                    });

                let rc = unsafe {
                    ltron_metal_submit_async(
                        self.handle,
                        slot,
                        deep_norm.as_ptr(),
                        wide_norm.as_ptr(),
                        b as u32,
                    )
                };
                assert_eq!(rc, 0, "Metal MPSGraph async submit failed (code {rc})");

                // Drain previous slot after submitting current slot so GPU queue never goes empty
                if let Some((p_slot, p_start, p_len)) = prev_meta.take() {
                    let wrc = unsafe {
                        ltron_metal_wait_slot(self.handle, p_slot, scores_raw.as_mut_ptr())
                    };
                    assert_eq!(wrc, 0, "Metal MPSGraph wait failed (code {wrc})");
                    for i in 0..p_len {
                        all[p_start + i] = PeakScores {
                            overall: scores_raw[i * 3],
                            shape: scores_raw[i * 3 + 1],
                            enrichment: scores_raw[i * 3 + 2],
                        };
                    }
                }

                prev_meta = Some((slot, start, b));
                batch_idx += 1;
                start += b;
            }

            if let Some((p_slot, p_start, p_len)) = prev_meta {
                let wrc =
                    unsafe { ltron_metal_wait_slot(self.handle, p_slot, scores_raw.as_mut_ptr()) };
                assert_eq!(wrc, 0, "Metal MPSGraph wait failed (code {wrc})");
                for i in 0..p_len {
                    all[p_start + i] = PeakScores {
                        overall: scores_raw[i * 3],
                        shape: scores_raw[i * 3 + 1],
                        enrichment: scores_raw[i * 3 + 2],
                    };
                }
            }

            all
        }
    }
}

#[cfg(all(target_os = "macos", not(feature = "portable-gemm")))]
pub use imp::MetalCnnEngine;
