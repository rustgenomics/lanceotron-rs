//! Pure-Rust UCSC BigWig v4 reader with parallel R-tree block decompression.
//!
//! Supports little-endian and big-endian BigWig files and all three UCSC data
//! section encodings (`bedGraph`, `varStep`, `fixedStep`).

use crate::{LtronError, Result};
use flate2::read::ZlibDecoder;
use memmap2::Mmap;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const BIGWIG_MAGIC_LE: u32 = 0x888F_FC26;
const BIGWIG_MAGIC_BE: u32 = 0x26FC_8F88;
const CHROM_TREE_MAGIC: u32 = 0x78CA_8C91;
const RTREE_MAGIC: u32 = 0x2468_ACE0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    #[inline]
    fn u16(self, b: &[u8]) -> u16 {
        let a: [u8; 2] = b[..2].try_into().unwrap();
        match self {
            Endian::Little => u16::from_le_bytes(a),
            Endian::Big => u16::from_be_bytes(a),
        }
    }
    #[inline]
    fn u32(self, b: &[u8]) -> u32 {
        let a: [u8; 4] = b[..4].try_into().unwrap();
        match self {
            Endian::Little => u32::from_le_bytes(a),
            Endian::Big => u32::from_be_bytes(a),
        }
    }
    #[inline]
    fn u64(self, b: &[u8]) -> u64 {
        let a: [u8; 8] = b[..8].try_into().unwrap();
        match self {
            Endian::Little => u64::from_le_bytes(a),
            Endian::Big => u64::from_be_bytes(a),
        }
    }
    #[inline]
    fn f32(self, b: &[u8]) -> f32 {
        f32::from_bits(self.u32(b))
    }
    #[inline]
    fn f64(self, b: &[u8]) -> f64 {
        f64::from_bits(self.u64(b))
    }
}

#[derive(Debug, Clone)]
pub struct ChromInfo {
    pub id: u32,
    pub name: String,
    pub length: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct BigWigInterval {
    pub start: u32,
    pub end: u32,
    pub val: f32,
}

#[derive(Debug, Clone, Copy)]
struct RTreeLeaf {
    start_chrom_ix: u32,
    end_chrom_ix: u32,
    data_offset: u64,
    data_size: u64,
}

/// Decoded single-chromosome dense coverage plus exact BigWig summary stats.
pub struct ChromCoverage {
    /// Dense 1-bp coverage array of length `chrom_len`. Missing bases are `0.0`.
    pub cov: Vec<f32>,
    /// Exact mean over *covered* bases only (`sum_val / bases_covered`), matching
    /// `pyBigWig.stats(chrom, type="mean", exact=True)[0]`.
    pub exact_chrom_mean: f64,
    /// Total sum of coverage values across all bases on this chromosome.
    pub sum_data: f64,
    /// Number of explicitly covered bases on this chromosome.
    pub bases_covered: u64,
}

/// Sorted sparse interval index for fast O(log N) exact `mean` queries
/// (used for `callPeaksInput` control tracks without materializing dense arrays).
pub struct ControlChromIntervals {
    intervals: Vec<BigWigInterval>,
    non_overlapping: bool,
}

impl ControlChromIntervals {
    /// Exact equivalent of `pyBigWig.stats(chrom, start, end, type="mean", exact=True)[0]`.
    /// Skips `NaN` values and returns `None` if no valid covered bases overlap `[start, end)`.
    pub fn exact_mean(&self, start: u32, end: u32) -> Option<f64> {
        if start >= end || self.intervals.is_empty() {
            return None;
        }
        let idx = if self.non_overlapping {
            self.intervals.partition_point(|iv| iv.end <= start)
        } else {
            0
        };
        let mut sum = 0.0_f64;
        let mut covered = 0_u64;
        for iv in &self.intervals[idx..] {
            if iv.start >= end {
                break;
            }
            if iv.val.is_nan() {
                continue;
            }
            let s = iv.start.max(start);
            let e = iv.end.min(end);
            if e > s {
                let len = (e - s) as u64;
                sum += len as f64 * iv.val as f64;
                covered += len;
            }
        }
        if covered == 0 {
            None
        } else {
            Some(sum / covered as f64)
        }
    }
}

pub struct BigWigReader {
    mmap: Mmap,
    endian: Endian,
    compressed: bool,
    uncompress_buf_size: usize,
    pub sum_data: f64,
    pub chroms: Vec<ChromInfo>,
    chrom_by_name: HashMap<String, usize>,
    leaves_by_chrom: HashMap<u32, Vec<RTreeLeaf>>,
}

impl BigWigReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        // Safety: standard read-only memory map of an immutable BigWig file.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 64 {
            return Err(LtronError::InvalidBigWig("file shorter than 64-byte header".into()));
        }

        let raw_magic = u32::from_le_bytes(mmap[0..4].try_into().unwrap());
        let endian = match raw_magic {
            BIGWIG_MAGIC_LE => Endian::Little,
            BIGWIG_MAGIC_BE => Endian::Big,
            _ => {
                return Err(LtronError::InvalidBigWig(format!(
                    "unexpected magic 0x{raw_magic:08x} (expected BigWig 0x888ffc26)"
                )));
            }
        };

        let _version = endian.u16(&mmap[4..6]);
        let chrom_tree_offset = endian.u64(&mmap[8..16]) as usize;
        let _full_data_offset = endian.u64(&mmap[16..24]) as usize;
        let full_index_offset = endian.u64(&mmap[24..32]) as usize;
        let total_summary_offset = endian.u64(&mmap[44..52]) as usize;
        let uncompress_buf_size = endian.u32(&mmap[52..56]);
        let compressed = uncompress_buf_size > 0;

        // Parse TotalSummary if present
        let mut sum_data = if total_summary_offset > 0 && total_summary_offset + 40 <= mmap.len() {
            endian.f64(&mmap[total_summary_offset + 24..total_summary_offset + 32])
        } else {
            0.0
        };

        // Parse chromosome B+ tree
        let mut chroms = Vec::new();
        parse_chrom_tree(&mmap, endian, chrom_tree_offset, &mut chroms)?;
        let chrom_by_name: HashMap<String, usize> = chroms
            .iter()
            .enumerate()
            .map(|(i, c)| (c.name.clone(), i))
            .collect();

        // Parse full-data R-tree
        let mut leaves = Vec::new();
        if full_index_offset > 0 && full_index_offset + 48 <= mmap.len() {
            parse_rtree(&mmap, endian, full_index_offset, &mut leaves)?;
        }

        let max_chrom_id = chroms.iter().map(|c| c.id).max();
        let mut leaves_by_chrom: HashMap<u32, Vec<RTreeLeaf>> = HashMap::new();
        for leaf in leaves {
            let Some(max_cid) = max_chrom_id else {
                continue;
            };
            if leaf.end_chrom_ix < leaf.start_chrom_ix || leaf.end_chrom_ix > max_cid {
                return Err(LtronError::InvalidBigWig(format!(
                    "R-tree leaf chrom range [{}..={}] out of bounds (max chrom id {max_cid})",
                    leaf.start_chrom_ix, leaf.end_chrom_ix
                )));
            }
            for cid in leaf.start_chrom_ix..=leaf.end_chrom_ix {
                leaves_by_chrom.entry(cid).or_default().push(leaf);
            }
        }

        let reader = Self {
            mmap,
            endian,
            compressed,
            uncompress_buf_size: (uncompress_buf_size as usize).min(64 * 1024 * 1024),
            sum_data,
            chroms,
            chrom_by_name,
            leaves_by_chrom,
        };

        // Fallback if TotalSummary was omitted in a non-standard BigWig
        if total_summary_offset == 0 {
            sum_data = reader
                .chroms
                .iter()
                .map(|c| {
                    reader
                        .decode_chrom_intervals(c.id)
                        .map(|ivs| {
                            ivs.iter()
                                .map(|iv| (iv.end.saturating_sub(iv.start)) as f64 * iv.val as f64)
                                .sum::<f64>()
                        })
                        .unwrap_or(0.0)
                })
                .sum();
            return Ok(Self { sum_data, ..reader });
        }

        Ok(reader)
    }

    pub fn chrom_info(&self, name: &str) -> Option<&ChromInfo> {
        self.chrom_by_name.get(name).map(|&i| &self.chroms[i])
    }

    /// Decode all intervals for a chromosome in parallel across R-tree blocks.
    pub fn decode_chrom_intervals(&self, chrom_id: u32) -> Result<Vec<BigWigInterval>> {
        let Some(leaves) = self.leaves_by_chrom.get(&chrom_id) else {
            return Ok(Vec::new());
        };
        if leaves.is_empty() {
            return Ok(Vec::new());
        }

        let block_results: Result<Vec<Vec<BigWigInterval>>> = leaves
            .par_iter()
            .map(|leaf| self.decode_leaf(leaf, chrom_id))
            .collect();
        let blocks = block_results?;

        let total_len: usize = blocks.iter().map(|b| b.len()).sum();
        let mut out = Vec::with_capacity(total_len);
        for b in blocks {
            out.extend_from_slice(&b);
        }
        Ok(out)
    }

    /// Decode dense 1-bp coverage array and exact summary stats for a chromosome in one pass
    /// without allocating an extra flattened `Vec<BigWigInterval>`.
    pub fn read_chrom_coverage(&self, chrom_name: &str) -> Result<ChromCoverage> {
        let info = self.chrom_info(chrom_name).ok_or_else(|| {
            LtronError::InvalidBigWig(format!("chromosome '{chrom_name}' not found"))
        })?;
        let chrom_len = info.length as usize;
        let mut cov = vec![0.0_f32; chrom_len];
        let mut sum_data = 0.0_f64;
        let mut bases_covered = 0_u64;

        let Some(leaves) = self.leaves_by_chrom.get(&info.id) else {
            return Ok(ChromCoverage {
                cov,
                exact_chrom_mean: 0.0,
                sum_data: 0.0,
                bases_covered: 0,
            });
        };

        // Decode in bounded chunks of leaves to keep peak intermediate RAM small
        const LEAF_CHUNK: usize = 256;
        for chunk in leaves.chunks(LEAF_CHUNK) {
            let block_results: Result<Vec<Vec<BigWigInterval>>> = chunk
                .par_iter()
                .map(|leaf| self.decode_leaf(leaf, info.id))
                .collect();
            for block in block_results? {
                for iv in block {
                    if iv.val.is_nan() {
                        continue;
                    }
                    let s = (iv.start as usize).min(chrom_len);
                    let e = (iv.end as usize).min(chrom_len);
                    if e > s {
                        cov[s..e].fill(iv.val);
                        let len = (e - s) as u64;
                        bases_covered += len;
                        sum_data += len as f64 * iv.val as f64;
                    }
                }
            }
        }

        let exact_chrom_mean = if bases_covered > 0 {
            sum_data / bases_covered as f64
        } else {
            0.0
        };

        Ok(ChromCoverage {
            cov,
            exact_chrom_mean,
            sum_data,
            bases_covered,
        })
    }

    /// Decode sparse sorted intervals for a control chromosome (`callPeaksInput`).
    pub fn read_control_chrom(&self, chrom_name: &str) -> Result<ControlChromIntervals> {
        let Some(info) = self.chrom_info(chrom_name) else {
            return Ok(ControlChromIntervals {
                intervals: Vec::new(),
                non_overlapping: true,
            });
        };
        let mut intervals = self.decode_chrom_intervals(info.id)?;
        let is_sorted = intervals
            .windows(2)
            .all(|w| (w[0].start, w[0].end) <= (w[1].start, w[1].end));
        if !is_sorted {
            intervals.sort_unstable_by_key(|iv| (iv.start, iv.end));
        }
        let non_overlapping = intervals.windows(2).all(|w| w[0].end <= w[1].start);
        Ok(ControlChromIntervals {
            intervals,
            non_overlapping,
        })
    }

    fn decode_leaf(&self, leaf: &RTreeLeaf, target_chrom_id: u32) -> Result<Vec<BigWigInterval>> {
        let start = leaf.data_offset as usize;
        let size = leaf.data_size as usize;
        let end = start.checked_add(size).ok_or_else(|| {
            LtronError::InvalidBigWig("R-tree leaf offset+size overflow".into())
        })?;
        if end > self.mmap.len() {
            return Err(LtronError::InvalidBigWig(format!(
                "R-tree leaf [{start}..{end}) exceeds file size {}",
                self.mmap.len()
            )));
        }

        let raw_slice = &self.mmap[start..end];
        let mut inflated = if self.compressed {
            Vec::with_capacity(self.uncompress_buf_size)
        } else {
            Vec::new()
        };
        let buf: &[u8] = if self.compressed {
            let mut decoder = ZlibDecoder::new(raw_slice);
            decoder.read_to_end(&mut inflated)?;
            &inflated
        } else {
            raw_slice
        };

        let mut out = Vec::new();
        let mut off = 0usize;
        while off + 24 <= buf.len() {
            let cid = self.endian.u32(&buf[off..off + 4]);
            let chrom_start = self.endian.u32(&buf[off + 4..off + 8]);
            let _chrom_end = self.endian.u32(&buf[off + 8..off + 12]);
            let item_step = self.endian.u32(&buf[off + 12..off + 16]);
            let item_span = self.endian.u32(&buf[off + 16..off + 20]);
            let sec_type = buf[off + 20];
            let item_count = self.endian.u16(&buf[off + 22..off + 24]) as usize;
            off += 24;

            let stride = match sec_type {
                1 => 12, // bedGraph: start(u32), end(u32), val(f32)
                2 => 8,  // varStep: start(u32), val(f32)
                3 => 4,  // fixedStep: val(f32)
                other => {
                    return Err(LtronError::InvalidBigWig(format!(
                        "unknown BigWig section type {other}"
                    )));
                }
            };
            let bytes_needed = item_count * stride;
            if off + bytes_needed > buf.len() {
                return Err(LtronError::InvalidBigWig(
                    "truncated BigWig data section".into(),
                ));
            }

            if cid == target_chrom_id {
                out.reserve(item_count);
                match sec_type {
                    1 => {
                        for i in 0..item_count {
                            let p = off + i * 12;
                            let s = self.endian.u32(&buf[p..p + 4]);
                            let e = self.endian.u32(&buf[p + 4..p + 8]);
                            let v = self.endian.f32(&buf[p + 8..p + 12]);
                            out.push(BigWigInterval {
                                start: s,
                                end: e,
                                val: v,
                            });
                        }
                    }
                    2 => {
                        for i in 0..item_count {
                            let p = off + i * 8;
                            let s = self.endian.u32(&buf[p..p + 4]);
                            let v = self.endian.f32(&buf[p + 4..p + 8]);
                            out.push(BigWigInterval {
                                start: s,
                                end: s.saturating_add(item_span),
                                val: v,
                            });
                        }
                    }
                    3 => {
                        for i in 0..item_count {
                            let p = off + i * 4;
                            let s = chrom_start.saturating_add((i as u32).saturating_mul(item_step));
                            let v = self.endian.f32(&buf[p..p + 4]);
                            out.push(BigWigInterval {
                                start: s,
                                end: s.saturating_add(item_span),
                                val: v,
                            });
                        }
                    }
                    _ => unreachable!(),
                }
            }
            off += bytes_needed;
        }
        Ok(out)
    }
}

fn parse_chrom_tree(
    data: &[u8],
    endian: Endian,
    offset: usize,
    out: &mut Vec<ChromInfo>,
) -> Result<()> {
    if offset + 32 > data.len() {
        return Err(LtronError::InvalidBigWig("chrom tree header out of bounds".into()));
    }
    let magic = endian.u32(&data[offset..offset + 4]);
    if magic != CHROM_TREE_MAGIC {
        return Err(LtronError::InvalidBigWig(format!(
            "invalid chrom tree magic 0x{magic:08x}"
        )));
    }
    let key_size = endian.u32(&data[offset + 8..offset + 12]) as usize;
    let val_size = endian.u32(&data[offset + 12..offset + 16]) as usize;
    if val_size < 8 {
        return Err(LtronError::InvalidBigWig("chrom tree val_size < 8".into()));
    }
    walk_bpt_node(data, endian, offset + 32, key_size, val_size, out)
}

fn walk_bpt_node(
    data: &[u8],
    endian: Endian,
    offset: usize,
    key_size: usize,
    val_size: usize,
    out: &mut Vec<ChromInfo>,
) -> Result<()> {
    if offset + 4 > data.len() {
        return Err(LtronError::InvalidBigWig("B+ tree node out of bounds".into()));
    }
    let is_leaf = data[offset];
    let count = endian.u16(&data[offset + 2..offset + 4]) as usize;
    let mut off = offset + 4;

    if is_leaf != 0 {
        let rec_size = key_size + val_size;
        if off + count * rec_size > data.len() {
            return Err(LtronError::InvalidBigWig("B+ tree leaf truncated".into()));
        }
        for _ in 0..count {
            let key_bytes = &data[off..off + key_size];
            let nul_pos = key_bytes.iter().position(|&b| b == 0).unwrap_or(key_size);
            let name = String::from_utf8_lossy(&key_bytes[..nul_pos]).into_owned();
            let val_off = off + key_size;
            let id = endian.u32(&data[val_off..val_off + 4]);
            let length = endian.u32(&data[val_off + 4..val_off + 8]);
            out.push(ChromInfo { id, name, length });
            off += rec_size;
        }
    } else {
        let rec_size = key_size + 8;
        if off + count * rec_size > data.len() {
            return Err(LtronError::InvalidBigWig("B+ tree internal node truncated".into()));
        }
        for _ in 0..count {
            let child_off = endian.u64(&data[off + key_size..off + key_size + 8]) as usize;
            walk_bpt_node(data, endian, child_off, key_size, val_size, out)?;
            off += rec_size;
        }
    }
    Ok(())
}

fn parse_rtree(
    data: &[u8],
    endian: Endian,
    offset: usize,
    out: &mut Vec<RTreeLeaf>,
) -> Result<()> {
    if offset + 48 > data.len() {
        return Err(LtronError::InvalidBigWig("R-tree header out of bounds".into()));
    }
    let magic = endian.u32(&data[offset..offset + 4]);
    if magic != RTREE_MAGIC {
        return Err(LtronError::InvalidBigWig(format!(
            "invalid R-tree magic 0x{magic:08x}"
        )));
    }
    walk_rtree_node(data, endian, offset + 48, out)
}

fn walk_rtree_node(
    data: &[u8],
    endian: Endian,
    offset: usize,
    out: &mut Vec<RTreeLeaf>,
) -> Result<()> {
    if offset + 4 > data.len() {
        return Err(LtronError::InvalidBigWig("R-tree node out of bounds".into()));
    }
    let is_leaf = data[offset];
    let count = endian.u16(&data[offset + 2..offset + 4]) as usize;
    let mut off = offset + 4;

    if is_leaf != 0 {
        if off + count * 32 > data.len() {
            return Err(LtronError::InvalidBigWig("R-tree leaf truncated".into()));
        }
        out.reserve(count);
        for _ in 0..count {
            let start_chrom_ix = endian.u32(&data[off..off + 4]);
            let end_chrom_ix = endian.u32(&data[off + 8..off + 12]);
            let data_offset = endian.u64(&data[off + 16..off + 24]);
            let data_size = endian.u64(&data[off + 24..off + 32]);
            out.push(RTreeLeaf {
                start_chrom_ix,
                end_chrom_ix,
                data_offset,
                data_size,
            });
            off += 32;
        }
    } else {
        if off + count * 24 > data.len() {
            return Err(LtronError::InvalidBigWig("R-tree internal node truncated".into()));
        }
        for _ in 0..count {
            let child_off = endian.u64(&data[off + 16..off + 24]) as usize;
            walk_rtree_node(data, endian, child_off, out)?;
            off += 24;
        }
    }
    Ok(())
}

/// Filter chromosomes matching LanceOtron's `get_genome_info(include_special_chromosomes=False)`.
pub fn is_canonical_chrom(name: &str) -> bool {
    !name.starts_with("chrUn")
        && !name.contains('_')
        && name != "chrM"
        && name != "chrEBV"
}
