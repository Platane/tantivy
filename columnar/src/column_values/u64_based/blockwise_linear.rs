use std::io::Write;
use std::ops::{Range, RangeInclusive};
use std::sync::Arc;
use std::{io, iter};

use common::{BinarySerializable, CountingWriter, DeserializeFrom, OwnedBytes};
use fastdivide::DividerU64;
use tantivy_bitpacker::{BitPacker, BitUnpacker, compute_num_bits};

use crate::MonotonicallyMappableToU64;
use crate::column_values::u64_based::line::Line;
use crate::column_values::u64_based::{ColumnCodec, ColumnCodecEstimator, ColumnStats};
use crate::column_values::{ColumnValues, VecColumn};

const BLOCK_SIZE: u32 = 512u32;

#[derive(Debug, Default)]
struct Block {
    line: Line,
    bit_unpacker: BitUnpacker,
    data_start_offset: usize,
}

impl Block {
    /// Returns exact inclusive `[min_val, max_val]` for all `x` in `lo_x..=hi_x`
    /// in pre-(min_value + gcd * val) space, or `None` if wrapping arithmetic could occur.
    #[inline]
    fn value_bounds(&self, lo_x: u32, hi_x: u32) -> Option<(u64, u64)> {
        let slope = self.line.slope;
        let (lp_min, lp_max): (i64, i64) = if slope < (1u64 << 63) {
            if (hi_x as u128) * (slope as u128) >= (1u128 << 63) {
                return None;
            }
            let lp_lo = (((lo_x as u64).wrapping_mul(slope) >> 32) as i32) as i64;
            let lp_hi = (((hi_x as u64).wrapping_mul(slope) >> 32) as i32) as i64;
            (lp_lo, lp_hi)
        } else {
            let neg_step = (1u128 << 64) - (slope as u128);
            if (hi_x as u128) * neg_step >= (1u128 << 63) {
                return None;
            }
            let lp_lo = (((lo_x as u64).wrapping_mul(slope) >> 32) as i32) as i64;
            let lp_hi = (((hi_x as u64).wrapping_mul(slope) >> 32) as i32) as i64;
            (lp_hi, lp_lo)
        };

        let bit_width = self.bit_unpacker.bit_width();
        if bit_width >= 64 {
            return None;
        }
        let max_diff = ((1u64 << bit_width) - 1) as i128;
        let intercept = self.line.intercept as i128;
        let min_v = intercept + (lp_min as i128);
        let max_v = intercept + (lp_max as i128) + max_diff;
        if min_v < 0 || max_v > u64::MAX as i128 {
            return None;
        }
        Some((min_v as u64, max_v as u64))
    }
}

impl BinarySerializable for Block {
    fn serialize<W: Write + ?Sized>(&self, writer: &mut W) -> io::Result<()> {
        self.line.serialize(writer)?;
        self.bit_unpacker.bit_width().serialize(writer)?;
        Ok(())
    }

    fn deserialize<R: io::Read>(reader: &mut R) -> io::Result<Self> {
        let line = Line::deserialize(reader)?;
        let bit_width = u8::deserialize(reader)?;
        Ok(Block {
            line,
            bit_unpacker: BitUnpacker::new(bit_width),
            data_start_offset: 0,
        })
    }
}

fn compute_num_blocks(num_vals: u32) -> u32 {
    num_vals.div_ceil(BLOCK_SIZE)
}

pub struct BlockwiseLinearEstimator {
    block: Vec<u64>,
    values_num_bytes: u64,
    meta_num_bytes: u64,
}

impl Default for BlockwiseLinearEstimator {
    fn default() -> Self {
        Self {
            block: Vec::with_capacity(BLOCK_SIZE as usize),
            values_num_bytes: 0u64,
            meta_num_bytes: 0u64,
        }
    }
}

impl BlockwiseLinearEstimator {
    fn flush_block_estimate(&mut self) {
        if self.block.is_empty() {
            return;
        }
        let column = VecColumn::from(std::mem::take(&mut self.block));
        let line = Line::train(&column);
        self.block = column.into();

        let mut max_value = 0u64;
        for (i, buffer_val) in self.block.iter().enumerate() {
            let interpolated_val = line.eval(i as u32);
            let val = buffer_val.wrapping_sub(interpolated_val);
            max_value = val.max(max_value);
        }
        let bit_width = compute_num_bits(max_value) as usize;
        self.values_num_bytes += (bit_width * self.block.len() + 7) as u64 / 8;
        self.meta_num_bytes += 1 + line.num_bytes();
    }
}

impl ColumnCodecEstimator for BlockwiseLinearEstimator {
    fn collect(&mut self, value: u64) {
        self.block.push(value);
        if self.block.len() == BLOCK_SIZE as usize {
            self.flush_block_estimate();
            self.block.clear();
        }
    }
    fn estimate(&self, stats: &ColumnStats) -> Option<u64> {
        let mut estimate = 4 + stats.num_bytes() + self.meta_num_bytes + self.values_num_bytes;
        if stats.gcd.get() > 1 {
            let estimate_gain_from_gcd =
                (stats.gcd.get() as f32).log2().floor() * stats.num_rows as f32 / 8.0f32;
            estimate = estimate.saturating_sub(estimate_gain_from_gcd as u64);
        }
        Some(estimate)
    }

    fn finalize(&mut self) {
        self.flush_block_estimate();
    }

    fn serialize(
        &self,
        stats: &ColumnStats,
        mut vals: &mut dyn Iterator<Item = u64>,
        wrt: &mut dyn Write,
    ) -> io::Result<()> {
        stats.serialize(wrt)?;
        let mut buffer = Vec::with_capacity(BLOCK_SIZE as usize);
        let num_blocks = compute_num_blocks(stats.num_rows) as usize;
        let mut blocks = Vec::with_capacity(num_blocks);

        let mut bit_packer = BitPacker::new();

        let gcd_divider = DividerU64::divide_by(stats.gcd.get());

        for _ in 0..num_blocks {
            buffer.clear();
            buffer.extend(
                (&mut vals)
                    .map(MonotonicallyMappableToU64::to_u64)
                    .take(BLOCK_SIZE as usize),
            );

            for buffer_val in buffer.iter_mut() {
                *buffer_val = gcd_divider.divide(*buffer_val - stats.min_value);
            }

            let line = Line::train(&VecColumn::from(buffer.to_vec()));

            assert!(!buffer.is_empty());

            for (i, buffer_val) in buffer.iter_mut().enumerate() {
                let interpolated_val = line.eval(i as u32);
                *buffer_val = buffer_val.wrapping_sub(interpolated_val);
            }

            let bit_width = buffer.iter().copied().map(compute_num_bits).max().unwrap();

            for &buffer_val in &buffer {
                bit_packer.write(buffer_val, bit_width, wrt)?;
            }

            blocks.push(Block {
                line,
                bit_unpacker: BitUnpacker::new(bit_width),
                data_start_offset: 0,
            });
        }

        bit_packer.close(wrt)?;

        assert_eq!(blocks.len(), num_blocks);

        let mut counting_wrt = CountingWriter::wrap(wrt);
        for block in &blocks {
            block.serialize(&mut counting_wrt)?;
        }
        let footer_len = counting_wrt.written_bytes();
        (footer_len as u32).serialize(&mut counting_wrt)?;

        Ok(())
    }
}

pub struct BlockwiseLinearCodec;

impl ColumnCodec<u64> for BlockwiseLinearCodec {
    type ColumnValues = BlockwiseLinearReader;

    type Estimator = BlockwiseLinearEstimator;

    fn load(mut bytes: OwnedBytes) -> io::Result<Self::ColumnValues> {
        let stats = ColumnStats::deserialize(&mut bytes)?;
        let footer_len: u32 = (&bytes[bytes.len() - 4..]).deserialize()?;
        let footer_offset = bytes.len() - 4 - footer_len as usize;
        let (data, mut footer) = bytes.split(footer_offset);
        let num_blocks = compute_num_blocks(stats.num_rows);
        let mut blocks: Vec<Block> = iter::repeat_with(|| Block::deserialize(&mut footer))
            .take(num_blocks as usize)
            .collect::<io::Result<_>>()?;
        let mut start_offset = 0;
        for block in &mut blocks {
            block.data_start_offset = start_offset;
            start_offset += (block.bit_unpacker.bit_width() as usize) * BLOCK_SIZE as usize / 8;
        }
        Ok(BlockwiseLinearReader {
            blocks: blocks.into_boxed_slice().into(),
            data,
            stats,
        })
    }
}

#[derive(Clone)]
pub struct BlockwiseLinearReader {
    blocks: Arc<[Block]>,
    data: OwnedBytes,
    stats: ColumnStats,
}

impl ColumnValues for BlockwiseLinearReader {
    #[inline(always)]
    fn get_val(&self, idx: u32) -> u64 {
        let block_id = (idx / BLOCK_SIZE) as usize;
        let idx_within_block = idx % BLOCK_SIZE;
        let block = &self.blocks[block_id];
        let interpoled_val: u64 = block.line.eval(idx_within_block);
        let block_bytes = &self.data[block.data_start_offset..];
        let bitpacked_diff = block.bit_unpacker.get(idx_within_block, block_bytes);
        // TODO optimize me! the line parameters could be tweaked to include the multiplication and
        // remove the dependency.
        self.stats.min_value
            + self
                .stats
                .gcd
                .get()
                .wrapping_mul(interpoled_val.wrapping_add(bitpacked_diff))
    }

    #[inline(always)]
    fn min_value(&self) -> u64 {
        self.stats.min_value
    }

    #[inline(always)]
    fn max_value(&self) -> u64 {
        self.stats.max_value
    }

    #[inline(always)]
    fn num_vals(&self) -> u32 {
        self.stats.num_rows
    }

    fn get_row_ids_for_value_range(
        &self,
        value_range: RangeInclusive<u64>,
        row_id_range: Range<u32>,
        positions: &mut Vec<u32>,
    ) {
        positions.clear();
        if value_range.is_empty()
            || *value_range.end() < self.stats.min_value
            || *value_range.start() > self.stats.max_value
        {
            return;
        }
        let start_row = row_id_range.start;
        let end_row = row_id_range.end.min(self.stats.num_rows);
        if start_row >= end_row {
            return;
        }

        let shifted_start = value_range.start().saturating_sub(self.stats.min_value);
        let shifted_end = value_range.end().saturating_sub(self.stats.min_value);
        let gcd = self.stats.gcd.get();
        let target_lo = shifted_start.div_ceil(gcd);
        let target_hi = shifted_end / gcd;
        if target_lo > target_hi {
            return;
        }

        let first_block = (start_row / BLOCK_SIZE) as usize;
        let last_block = ((end_row - 1) / BLOCK_SIZE) as usize;

        for block_id in first_block..=last_block {
            let block = &self.blocks[block_id];
            let block_row_start = (block_id as u32) * BLOCK_SIZE;
            let lo_in_block = start_row.saturating_sub(block_row_start);
            let hi_in_block = (end_row - block_row_start).min(BLOCK_SIZE);

            if let Some((block_min, block_max)) = block.value_bounds(lo_in_block, hi_in_block - 1) {
                if target_hi < block_min || target_lo > block_max {
                    continue;
                }
            }

            let block_bytes = &self.data[block.data_start_offset..];
            if block.bit_unpacker.bit_width() == 0 {
                for idx_in_block in lo_in_block..hi_in_block {
                    let val = block.line.eval(idx_in_block);
                    if val >= target_lo && val <= target_hi {
                        positions.push(block_row_start + idx_in_block);
                    }
                }
            } else {
                for idx_in_block in lo_in_block..hi_in_block {
                    let interpolated = block.line.eval(idx_in_block);
                    let diff = block.bit_unpacker.get(idx_in_block, block_bytes);
                    let val = interpolated.wrapping_add(diff);
                    if val >= target_lo && val <= target_hi {
                        positions.push(block_row_start + idx_in_block);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column_values::u64_based::tests::create_and_validate;

    // A block boundary where a high run ends and a low run begins: y0 ≈ 2^32, y511 ≈ 0.
    // This large jump used to cause an overflow which made us render all value on 64b
    // when 32 was enough.
    fn large_descending_jump_vals() -> Vec<u64> {
        let high_start: u64 = 4_294_967_039; // ≈ 2^32 - 257
        (0u64..256)
            .map(|i| high_start + i)
            .chain(0u64..256)
            .collect()
    }

    #[test]
    fn test_blockwise_linear_large_descending_jump_uses_at_most_32bit() {
        let vals = large_descending_jump_vals();
        let (_, actual_rate) =
            create_and_validate::<BlockwiseLinearCodec>(&vals, "large descending jump").unwrap();
        assert!(
            actual_rate <= 0.6,
            "compression rate {actual_rate:.3} is too high (bug: 64-bit residuals)"
        );
    }

    #[test]
    fn test_with_codec_data_sets_simple() {
        create_and_validate::<BlockwiseLinearCodec>(
            &[11, 20, 40, 20, 10, 10, 10, 10, 10, 10],
            "simple test",
        )
        .unwrap();
    }

    #[test]
    fn test_blockwise_linear_get_row_ids_for_value_range_matches_scan() {
        use crate::column_values::u64_based::serialize_and_load_u64_based_column_values;
        use crate::column_values::u64_based::CodecType;

        let datasets: Vec<Vec<u64>> = vec![
            // Multi-block sequential runs (like tie_breaker / CompactSpaceU64)
            (0u64..3000)
                .map(|i| 10_000_000 + (i / 700) * 1_000_000 + (i % 700))
                .collect(),
            // Descending runs with jitter
            (0u64..2500)
                .map(|i| 50_000_000 - (i * 13) + (i % 7))
                .collect(),
            // GCD > 1 (like millisecond timestamps)
            (0u64..2000)
                .map(|i| 1_700_000_000_000 + (i / 3) * 1000)
                .collect(),
            // Large descending jump inside a single block
            large_descending_jump_vals(),
            // Near u64::MAX values
            (0u64..1500)
                .map(|i| u64::MAX - 5000 + (i % 4000))
                .collect(),
        ];

        for vals in datasets {
            let reader = serialize_and_load_u64_based_column_values(
                &vals.as_slice(),
                &[CodecType::BlockwiseLinear],
            );
            let min_v = vals.iter().copied().min().unwrap();
            let max_v = vals.iter().copied().max().unwrap();
            let queries = [
                (min_v..=min_v),
                (max_v..=max_v),
                (vals[vals.len() / 2]..=vals[vals.len() / 2]),
                (min_v.saturating_sub(10)..=min_v.saturating_sub(1)),
                (max_v.saturating_add(1)..=max_v.saturating_add(10)),
                (vals[100].min(vals[vals.len() - 100])..=vals[100].max(vals[vals.len() - 100])),
                (0..=u64::MAX),
            ];
            let slices = [
                0..vals.len() as u32,
                17..vals.len() as u32 - 19,
                510..520.min(vals.len() as u32),
                512..1024.min(vals.len() as u32),
                0..1,
            ];
            let mut got = Vec::new();
            for q in &queries {
                for sl in &slices {
                    if sl.start >= sl.end {
                        continue;
                    }
                    reader.get_row_ids_for_value_range(q.clone(), sl.clone(), &mut got);
                    let expected: Vec<u32> = (sl.start..sl.end)
                        .filter(|&r| q.contains(&vals[r as usize]))
                        .collect();
                    assert_eq!(got, expected, "mismatch for query={q:?} slice={sl:?}");
                }
            }
        }
    }

    #[test]
    fn test_with_codec_data_sets_simple_gcd() {
        let (_, actual_compression_rate) = create_and_validate::<BlockwiseLinearCodec>(
            &[10, 20, 40, 20, 10, 10, 10, 10, 10, 10],
            "name",
        )
        .unwrap();
        assert_eq!(actual_compression_rate, 0.175);
    }

    #[test]
    fn test_with_codec_data_sets() {
        let data_sets = crate::column_values::u64_based::tests::get_codec_test_datasets();
        for (mut data, name) in data_sets {
            create_and_validate::<BlockwiseLinearCodec>(&data, name);
            data.reverse();
            create_and_validate::<BlockwiseLinearCodec>(&data, name);
        }
    }

    #[test]
    fn test_blockwise_linear_fast_field_rand() {
        for _ in 0..500 {
            let mut data = (0..1 + rand::random::<u8>() as usize)
                .map(|_| rand::random::<i64>() as u64 / 2)
                .collect::<Vec<_>>();
            create_and_validate::<BlockwiseLinearCodec>(&data, "rand");
            data.reverse();
            create_and_validate::<BlockwiseLinearCodec>(&data, "rand");
        }
    }
}
