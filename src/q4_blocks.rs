//! What GPTQ (`gptq.rs`) and AWQ (`awq.rs`) projections share: reading their
//! raw tensors, and rewriting their 4-bit codes as blocks of 32 values.
//!
//! The blocks run along the input dimension, one stored row an output channel
//! (transposed storage): a header starting with the group's `f16` scale as it
//! is stored, then 16 bytes of codes, value `j` in the low half of byte `j`
//! and value `j + 16` in its high half.

use crate::weights::dequantized_from;
use magnetar_runtime::model::{ModelDType, ModelQuantizationFormat, ModelTensorMetadata};
use magnetar_runtime::packed_weight::TRANSPOSED_STORAGE_LAYOUT;
use magnetar_runtime::production_model_ingestion::ProductionIngestionError;
use magnetar_runtime::quantization::{Q4_0_BLOCK_BYTES, Q4_ZP_BLOCK_BYTES, Q8_0_BLOCK_ELEMENTS};

/// Values in a block.
pub(crate) const BLOCK_VALUES: usize = Q8_0_BLOCK_ELEMENTS as usize;
/// Bytes of a block's codes.
const CODE_BYTES: usize = BLOCK_VALUES / 2;

/// The block a projection is rewritten as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockForm {
    /// The scale alone: every zero-point is 8.
    Q4_0,
    /// The scale, the group's zero-point and a zero byte.
    Q4Zp,
}

/// Converts one IEEE 754 binary16 ("half float") value to `f32`, exactly.
/// Verbatim-ported algorithm (not shared with `loaders/gguf/src/
/// dequantize.rs`, since each externalized crate carries its own copy rather
/// than depending on `magnetar-runtime`'s `pub(crate)` version).
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = (bits >> 10) & 0x1F;
    let mantissa = u32::from(bits & 0x3FF);
    let magnitude_bits = if exponent == 0 {
        if mantissa == 0 {
            0
        } else {
            let mut mantissa = mantissa;
            let mut shift = 0u32;
            while mantissa & 0x400 == 0 {
                mantissa <<= 1;
                shift += 1;
            }
            mantissa &= 0x3FF;
            let f32_exponent = 127 - 15 - shift + 1;
            (f32_exponent << 23) | (mantissa << 13)
        }
    } else if exponent == 0x1F {
        (0xFFu32 << 23) | (mantissa << 13)
    } else {
        let f32_exponent = (i32::from(exponent) - 15 + 127) as u32;
        (f32_exponent << 23) | (mantissa << 13)
    };
    f32::from_bits(sign | magnitude_bits)
}

pub(crate) fn read_i32_le(
    bytes: &[u8],
    reason: &str,
) -> Result<Vec<i32>, ProductionIngestionError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(ProductionIngestionError::MalformedMetadata {
            reason: format!(
                "{reason}: byte length {} is not a multiple of 4",
                bytes.len()
            ),
        });
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect())
}

/// The bits of each `f16`; one that is not finite scales no value.
pub(crate) fn read_f16_le(
    bytes: &[u8],
    reason: &str,
) -> Result<Vec<u16>, ProductionIngestionError> {
    if !bytes.len().is_multiple_of(2) {
        return Err(ProductionIngestionError::MalformedMetadata {
            reason: format!(
                "{reason}: byte length {} is not a multiple of 2",
                bytes.len()
            ),
        });
    }
    let bits: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| u16::from_le_bytes(*chunk))
        .collect();
    if let Some(index) = bits.iter().position(|bits| bits & 0x7C00 == 0x7C00) {
        return Err(ProductionIngestionError::MalformedMetadata {
            reason: format!("{reason}[{index}] is not finite"),
        });
    }
    Ok(bits)
}

/// `outputs` rows of `row_blocks` blocks. `block(output, index)` gives a
/// block's header and its codes, four bits each: values 0 to 15 in the first
/// word, 16 to 31 in the second.
pub(crate) fn write_blocks<const HEADER: usize>(
    outputs: usize,
    row_blocks: usize,
    block: impl Fn(usize, usize) -> ([u8; HEADER], [u64; 2]),
) -> Vec<u8> {
    /// Output channels whose codes share a cache line.
    const TILE: usize = 16;
    let block_bytes = HEADER + CODE_BYTES;
    let mut blocks = vec![0; outputs * row_blocks * block_bytes];
    for tile in (0..outputs).step_by(TILE) {
        for index in 0..row_blocks {
            for o in tile..(tile + TILE).min(outputs) {
                let (header, [low, high]) = block(o, index);
                let at = (o * row_blocks + index) * block_bytes;
                let (head, quants) = blocks[at..at + block_bytes].split_at_mut(HEADER);
                head.copy_from_slice(&header);
                for (j, quant) in quants.iter_mut().enumerate() {
                    let nibble = |codes: u64| (codes >> (4 * j)) as u8 & 0xF;
                    *quant = nibble(low) | nibble(high) << 4;
                }
            }
        }
    }
    blocks
}

/// The one tensor that replaces a projection's raw siblings, of
/// `[in_features, out_features]`: blocks of `form`, or else the `F32` values
/// `undone` was dequantized to. Its bytes are derived, so it declares no
/// digest and no meaningful offset.
pub(crate) fn projection_placeholder(
    name: String,
    in_features: u64,
    out_features: u64,
    form: Option<BlockForm>,
    undone: ModelQuantizationFormat,
) -> ModelTensorMetadata {
    let blocks = in_features / Q8_0_BLOCK_ELEMENTS * out_features;
    let (storage_dtype, size_bytes) = match form {
        Some(BlockForm::Q4_0) => (ModelDType::Q4, blocks * Q4_0_BLOCK_BYTES),
        Some(BlockForm::Q4Zp) => (ModelDType::Q4Zp, blocks * Q4_ZP_BLOCK_BYTES),
        None => (ModelDType::F32, in_features * out_features * 4),
    };
    ModelTensorMetadata {
        name,
        shape: vec![in_features, out_features],
        storage_dtype,
        layout: form.map(|_| TRANSPOSED_STORAGE_LAYOUT.to_string()),
        shard: None,
        offset_bytes: Some(0),
        size_bytes: Some(size_bytes),
        quantization: form.is_none().then(|| dequantized_from(undone)),
        expected_compute_dtype: None,
        digest: None,
    }
}

/// Asserts that `blocks`, `Q4Zp` rows of one output channel each, hold the
/// very `[inputs, outputs]` `F32` values of `dequantized`.
#[cfg(test)]
pub(crate) fn assert_q4_zp_blocks_hold(
    blocks: Vec<u8>,
    inputs: usize,
    outputs: usize,
    dequantized: &[u8],
) {
    use magnetar_runtime::packed_weight::{PackedWeight, PackedWeightFormat};
    let values = PackedWeight::new(
        PackedWeightFormat::Q4Zp,
        outputs as u64,
        inputs as u64,
        true,
        blocks,
    )
    .expect("well-formed Q4Zp blocks")
    .dequantize();
    assert_eq!(values.shape, [inputs as u64, outputs as u64]);
    let (expected, []) = dequantized.as_chunks::<4>() else {
        panic!("{} bytes are no f32 values", dequantized.len());
    };
    assert_eq!(values.data.len(), expected.len());
    for (index, (value, expected)) in values.data.iter().zip(expected).enumerate() {
        assert_eq!(
            value.to_bits(),
            f32::from_le_bytes(*expected).to_bits(),
            "input {}, output {}",
            index / outputs,
            index % outputs
        );
    }
}
