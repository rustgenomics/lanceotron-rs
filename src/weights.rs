//! Binary LWT1 weight & StandardScaler loader with CRC32 verification and
//! embedded pretrained LanceOtron v5_03 weights.

use crate::{LtronError, Result};
use std::fs;
use std::path::Path;

const LWT_MAGIC: &[u8; 4] = b"LWT1";
const LWT_VERSION: u32 = 1;

/// Pretrained LanceOtron v5_03 weights embedded directly into the binary (~1.59 MB).
pub static EMBEDDED_WEIGHTS_V5_03: &[u8] = include_bytes!("../weights/lanceotron_v5_03.lwt");

pub struct ModelWeights {
    pub leaky_alpha: f32,
    pub wide_mean: [f64; 12],
    pub wide_scale: [f64; 12],
    pub deep_mean: Vec<f64>,  // [2000]
    pub deep_scale: Vec<f64>, // [2000]

    // Folded Conv1D weights: (K, C_in, C_out) row-major
    pub conv1_w: Vec<f32>, // (9, 1, 70) -> 630
    pub conv1_b: Vec<f32>, // (70,)
    pub conv2_w: Vec<f32>, // (6, 70, 120) -> 50_400
    pub conv2_b: Vec<f32>, // (120,)
    pub conv3_w: Vec<f32>, // (6, 120, 120) -> 86_400
    pub conv3_b: Vec<f32>, // (120,)
    pub conv4_w: Vec<f32>, // (6, 120, 120) -> 86_400
    pub conv4_b: Vec<f32>, // (120,)
    pub conv5_w: Vec<f32>, // (6, 120, 120) -> 86_400
    pub conv5_b: Vec<f32>, // (120,)

    // Folded / head Dense weights: (In, Out) row-major
    pub deep_dense_w: Vec<f32>, // (120, 10)
    pub deep_dense_b: Vec<f32>, // (10,)
    pub shape_w: Vec<f32>,      // (1250, 2)
    pub shape_b: Vec<f32>,      // (2,)
    pub pvalue_w: Vec<f32>,     // (12, 2)
    pub pvalue_b: Vec<f32>,     // (2,)
    pub wd1_w: Vec<f32>,        // (1264, 70)
    pub wd1_b: Vec<f32>,        // (70,)
    pub wd2_w: Vec<f32>,        // (70, 70)
    pub wd2_b: Vec<f32>,        // (70,)
    pub overall_w: Vec<f32>,    // (70, 2)
    pub overall_b: Vec<f32>,    // (2,)
}

impl ModelWeights {
    pub fn load_embedded() -> Result<Self> {
        Self::from_bytes(EMBEDDED_WEIGHTS_V5_03)
    }

    pub fn load_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < 16 {
            return Err(LtronError::InvalidWeights("file shorter than 16-byte header".into()));
        }
        if &data[0..4] != LWT_MAGIC {
            return Err(LtronError::InvalidWeights("bad LWT1 magic".into()));
        }
        let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
        if version != LWT_VERSION {
            return Err(LtronError::InvalidWeights(format!(
                "unsupported LWT version {version} (expected {LWT_VERSION})"
            )));
        }
        let leaky_alpha = f32::from_le_bytes(data[8..12].try_into().unwrap());
        let expected_crc = u32::from_le_bytes(data[12..16].try_into().unwrap());
        let payload = &data[16..];
        let actual_crc = crc32fast::hash(payload);
        if actual_crc != expected_crc {
            return Err(LtronError::InvalidWeights(format!(
                "CRC32 mismatch: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )));
        }

        let mut cursor = Cursor::new(payload);
        let wide_mean_v = cursor.read_f64_vec(12)?;
        let wide_scale_v = cursor.read_f64_vec(12)?;
        let deep_mean = cursor.read_f64_vec(2000)?;
        let deep_scale = cursor.read_f64_vec(2000)?;

        let conv1_w = cursor.read_f32_vec(9 * 70)?;
        let conv1_b = cursor.read_f32_vec(70)?;
        let conv2_w = cursor.read_f32_vec(6 * 70 * 120)?;
        let conv2_b = cursor.read_f32_vec(120)?;
        let conv3_w = cursor.read_f32_vec(6 * 120 * 120)?;
        let conv3_b = cursor.read_f32_vec(120)?;
        let conv4_w = cursor.read_f32_vec(6 * 120 * 120)?;
        let conv4_b = cursor.read_f32_vec(120)?;
        let conv5_w = cursor.read_f32_vec(6 * 120 * 120)?;
        let conv5_b = cursor.read_f32_vec(120)?;

        let deep_dense_w = cursor.read_f32_vec(120 * 10)?;
        let deep_dense_b = cursor.read_f32_vec(10)?;
        let shape_w = cursor.read_f32_vec(1250 * 2)?;
        let shape_b = cursor.read_f32_vec(2)?;
        let pvalue_w = cursor.read_f32_vec(12 * 2)?;
        let pvalue_b = cursor.read_f32_vec(2)?;
        let wd1_w = cursor.read_f32_vec(1264 * 70)?;
        let wd1_b = cursor.read_f32_vec(70)?;
        let wd2_w = cursor.read_f32_vec(70 * 70)?;
        let wd2_b = cursor.read_f32_vec(70)?;
        let overall_w = cursor.read_f32_vec(70 * 2)?;
        let overall_b = cursor.read_f32_vec(2)?;

        if cursor.remaining() != 0 {
            return Err(LtronError::InvalidWeights(format!(
                "unexpected trailing {} bytes in LWT1 payload",
                cursor.remaining()
            )));
        }

        let wide_mean: [f64; 12] = wide_mean_v.try_into().unwrap();
        let wide_scale: [f64; 12] = wide_scale_v.try_into().unwrap();

        Ok(Self {
            leaky_alpha,
            wide_mean,
            wide_scale,
            deep_mean,
            deep_scale,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            conv3_w,
            conv3_b,
            conv4_w,
            conv4_b,
            conv5_w,
            conv5_b,
            deep_dense_w,
            deep_dense_b,
            shape_w,
            shape_b,
            pvalue_w,
            pvalue_b,
            wd1_w,
            wd1_b,
            wd2_w,
            wd2_b,
            overall_w,
            overall_b,
        })
    }

    /// Normalize a single 12-dim wide row using the trained `StandardScaler`.
    #[inline]
    pub fn transform_wide_row(&self, raw: &[f64], out: &mut [f32]) {
        debug_assert_eq!(raw.len(), 12);
        debug_assert_eq!(out.len(), 12);
        for j in 0..12 {
            let s = if self.wide_scale[j] == 0.0 {
                1.0
            } else {
                self.wide_scale[j]
            };
            out[j] = ((raw[j] - self.wide_mean[j]) / s) as f32;
        }
    }

    /// Per-peak z-score (`StandardScaler().fit_transform(X_deep.T).T`) followed by
    /// trained column-wise `standard_scaler_deep.transform(...)`.
    #[inline]
    pub fn transform_deep_row(&self, raw: &[f32], out: &mut [f32]) {
        debug_assert_eq!(raw.len(), 2000);
        debug_assert_eq!(out.len(), 2000);
        let mean = raw.iter().map(|&x| x as f64).sum::<f64>() / 2000.0;
        let var = raw
            .iter()
            .map(|&x| {
                let d = x as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / 2000.0;
        let std = var.sqrt();
        // Guard constant non-zero windows against f64 cancellation producing std ~ 1e-16
        let eps_floor = 10.0 * f64::EPSILON * mean.abs();
        let inv_std = if std <= eps_floor { 0.0 } else { 1.0 / std };
        for t in 0..2000 {
            let z = (raw[t] as f64 - mean) * inv_std;
            let s = if self.deep_scale[t] == 0.0 {
                1.0
            } else {
                self.deep_scale[t]
            };
            out[t] = ((z - self.deep_mean[t]) / s) as f32;
        }
    }
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn read_f64_vec(&mut self, n: usize) -> Result<Vec<f64>> {
        let bytes = n * 8;
        if self.pos + bytes > self.buf.len() {
            return Err(LtronError::InvalidWeights("truncated f64 array".into()));
        }
        let mut out = Vec::with_capacity(n);
        for chunk in self.buf[self.pos..self.pos + bytes].chunks_exact(8) {
            out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
        }
        self.pos += bytes;
        Ok(out)
    }
    fn read_f32_vec(&mut self, n: usize) -> Result<Vec<f32>> {
        let bytes = n * 4;
        if self.pos + bytes > self.buf.len() {
            return Err(LtronError::InvalidWeights("truncated f32 array".into()));
        }
        let mut out = Vec::with_capacity(n);
        for chunk in self.buf[self.pos..self.pos + bytes].chunks_exact(4) {
            out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        self.pos += bytes;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transform_deep_row_constant_nonzero_no_blowup() {
        let weights = ModelWeights::load_embedded().unwrap();
        let raw_zero = vec![0.0_f32; 2000];
        let raw_const = vec![7.3_f32; 2000];
        let mut out_zero = vec![0.0_f32; 2000];
        let mut out_const = vec![0.0_f32; 2000];
        weights.transform_deep_row(&raw_zero, &mut out_zero);
        weights.transform_deep_row(&raw_const, &mut out_const);
        for (a, b) in out_zero.iter().zip(out_const.iter()) {
            assert!(
                (a - b).abs() < 1e-6,
                "constant non-zero row diverged from zero row: {a} vs {b}"
            );
        }
    }
}
