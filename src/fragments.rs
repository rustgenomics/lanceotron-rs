//! Direct `.fragments.bed` / `.fragments.bed.gz` coverage loader.
//!
//! Enables calling LanceOtron peaks straight from Drongo / chromap fragment files
//! without an intermediate BigWig write/read round-trip.

use crate::bigwig::{is_canonical_chrom, ChromCoverage};
use crate::{LtronError, Result};
use flate2::read::MultiGzDecoder;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read};
use std::path::Path;

pub struct FragmentStore {
    pub sum_data: f64,
    pub chrom_lengths: FxHashMap<String, u32>,
    intervals_by_chrom: FxHashMap<String, Vec<(u32, u32)>>,
}

impl FragmentStore {
    /// Load fragments from plain or gzip/BGZF BED (`.fragments.bed.gz`, `.bed.gz`, `.bed`)
    /// using a single-open buffered peek (safe for FIFOs / process substitutions).
    ///
    /// When `include_special_chroms` is false, non-canonical chromosomes (`chrM`, `chrEBV`,
    /// `chrUn*`, `*_*`) are skipped so mitochondrial reads do not distort `sum_data` / `rphm`.
    /// Optional `chrom_sizes_path` supplies exact chromosome lengths (`name\tlength`);
    /// if omitted, each chromosome length defaults to `max_end + 200_000`.
    pub fn load<P: AsRef<Path>>(
        path: P,
        chrom_sizes_path: Option<&Path>,
        include_special_chroms: bool,
    ) -> Result<Self> {
        let mut chrom_lengths: FxHashMap<String, u32> = FxHashMap::default();
        if let Some(cs_path) = chrom_sizes_path {
            let f = File::open(cs_path)?;
            for line in BufReader::new(f).lines() {
                let line = line?;
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let mut parts = trimmed.split_whitespace();
                if let (Some(c), Some(len_s)) = (parts.next(), parts.next()) {
                    let len: u32 = len_s.parse().map_err(|_| {
                        LtronError::InvalidInput(format!("bad chrom size for {c}: {len_s}"))
                    })?;
                    chrom_lengths.insert(c.to_string(), len);
                }
            }
        }

        // Single-open buffered peek so FIFOs / `/dev/fd/*` work cleanly
        let mut file = File::open(path.as_ref())?;
        let mut magic = [0u8; 2];
        let mut peeked = 0usize;
        while peeked < 2 {
            let n = file.read(&mut magic[peeked..])?;
            if n == 0 {
                break;
            }
            peeked += n;
        }
        let is_gz = peeked == 2 && magic == [0x1f, 0x8b];
        let chained = Cursor::new(magic[..peeked].to_vec()).chain(file);
        let reader: Box<dyn Read> = if is_gz {
            Box::new(MultiGzDecoder::new(chained))
        } else {
            Box::new(chained)
        };
        let mut br = BufReader::with_capacity(256 * 1024, reader);
        let mut line = String::new();

        let mut intervals_by_chrom: FxHashMap<String, Vec<(u32, u32)>> = FxHashMap::default();
        let mut max_end_by_chrom: FxHashMap<String, u32> = FxHashMap::default();
        let mut sum_data = 0.0_f64;

        loop {
            line.clear();
            let read_n = br.read_line(&mut line)?;
            if read_n == 0 {
                break;
            }
            let s = line.trim_end();
            if s.is_empty()
                || s.starts_with('#')
                || s.starts_with("track ")
                || s.starts_with("browser ")
            {
                continue;
            }
            let mut it = s.split('\t');
            let (Some(chrom), Some(start_s), Some(end_s)) = (it.next(), it.next(), it.next()) else {
                continue;
            };
            if !include_special_chroms && !is_canonical_chrom(chrom) {
                continue;
            }
            let start: u32 = start_s.parse().map_err(|_| {
                LtronError::InvalidInput(format!("invalid start coordinate: {start_s}"))
            })?;
            let end: u32 = end_s.parse().map_err(|_| {
                LtronError::InvalidInput(format!("invalid end coordinate: {end_s}"))
            })?;
            if end <= start {
                continue;
            }

            let clamped_end = if let Some(&clen) = chrom_lengths.get(chrom) {
                end.min(clen)
            } else {
                end
            };
            if clamped_end <= start {
                continue;
            }

            sum_data += (clamped_end - start) as f64;
            if let Some(vec) = intervals_by_chrom.get_mut(chrom) {
                vec.push((start, clamped_end));
            } else {
                intervals_by_chrom.insert(chrom.to_string(), vec![(start, clamped_end)]);
            }
            if let Some(m) = max_end_by_chrom.get_mut(chrom) {
                if clamped_end > *m {
                    *m = clamped_end;
                }
            } else {
                max_end_by_chrom.insert(chrom.to_string(), clamped_end);
            }
        }

        // Fill in inferred lengths for chromosomes absent from chrom_sizes
        for (c, max_end) in max_end_by_chrom {
            chrom_lengths
                .entry(c)
                .or_insert_with(|| max_end.saturating_add(200_000));
        }

        Ok(Self {
            sum_data,
            chrom_lengths,
            intervals_by_chrom,
        })
    }

    pub fn chrom_names(&self) -> Vec<String> {
        self.intervals_by_chrom.keys().cloned().collect()
    }

    /// Build 1-bp pileup coverage via O(N) difference array and release this
    /// chromosome's stored fragment intervals to minimize peak RSS.
    ///
    /// Uses dense chromosome mean (`sum_data / chrom_len`) by default to match
    /// `deepTools bamCoverage` dense BigWigs (which write explicit `0.0` intervals),
    /// preventing 7-20x threshold inflation on sparse ATAC / CUT&RUN libraries.
    pub fn take_chrom_coverage(&mut self, chrom: &str, sparse_chrom_mean: bool) -> Result<ChromCoverage> {
        let chrom_len = *self.chrom_lengths.get(chrom).ok_or_else(|| {
            LtronError::InvalidInput(format!("unknown chromosome '{chrom}'"))
        })? as usize;

        let mut diff = vec![0i32; chrom_len + 1];
        if let Some(ivs) = self.intervals_by_chrom.remove(chrom) {
            for (s, e) in ivs {
                let s = (s as usize).min(chrom_len);
                let e = (e as usize).min(chrom_len);
                if e > s {
                    diff[s] += 1;
                    diff[e] -= 1;
                }
            }
        }

        let mut cov = vec![0.0_f32; chrom_len];
        let mut acc = 0i32;
        let mut sum_data = 0.0_f64;
        let mut bases_covered = 0_u64;

        for i in 0..chrom_len {
            acc += diff[i];
            if acc > 0 {
                let v = acc as f32;
                cov[i] = v;
                sum_data += acc as f64;
                bases_covered += 1;
            }
        }

        let exact_chrom_mean = if sparse_chrom_mean {
            if bases_covered > 0 {
                sum_data / bases_covered as f64
            } else {
                0.0
            }
        } else if chrom_len > 0 {
            sum_data / chrom_len as f64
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
}
