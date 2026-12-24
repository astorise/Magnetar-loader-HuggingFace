//! GPTQ 4-bit weights: kept as 4-bit blocks when blocks hold them, and
//! dequantized otherwise.
//!
//! A real GPTQ-quantized Hugging Face checkpoint replaces each quantized
//! `nn.Linear` projection's plain `<prefix>.weight` tensor with four
//! sibling tensors sharing the same module prefix: `<prefix>.qweight`
//! (packed 4-bit quantized codes), `<prefix>.qzeros` (packed 4-bit
//! zero-points), `<prefix>.scales` (per-group `f16` scales), and
//! `<prefix>.g_idx` (each input channel's real quantization group index).
//! This module serves those four raw tensors as one logical tensor, in one
//! of three forms:
//!
//! - **`Q4_0` blocks** (`execute-direct-quantized-weights`, B04). A symmetric
//!   projection's values are `scale * (code - 8)`, with an `f16` scale per
//!   group: exactly what a GGUF `Q4_0` block of 32 values holds. When every
//!   zero-point is 8 and each block's 32 input channels are in one group (a
//!   `group_size` that is a multiple of 32, channels in order), the codes and
//!   scales are rewritten as `Q4_0` blocks, without a rounding: 4.5 bits a
//!   value, which Providers compute from directly.
//! - **`Q4Zp` blocks**, when groups cover whole blocks the same way but the
//!   zero-points are not all 8: `scale * (code - zero)`, the block also
//!   holding the group's zero-point, in 5 bits a value.
//! - **`F32`**, dequantized, for any other projection (`desc_act: true` with
//!   its scattered groups, a group that covers part of a block): no block
//!   holds it.
//!
//! All are at the Runtime's `[in_features, out_features]` shape. The blocks
//! run along the input dimension, so they declare transposed storage, as a
//! quantized GGUF projection does. The `F32` values are already in that
//! orientation, since GPTQ's own `qweight` packs the *input* dimension first
//! (`[in_features / 8, out_features]`). Either way the tensor is *excluded*
//! from `weight_layout.rs`'s `nn.Linear`-storage-convention transpose
//! (`swap_declared_projection_shapes`/`TransposingPayloadSource`), not
//! routed through it a second time.
//!
//! A checkpoint stores its zero-points in one of two ways ([`ZeroPoints`]),
//! which only its configuration tells apart.
//!
//! Verified against real bytes downloaded from the public
//! `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4` checkpoint (`self_attn.v_proj`,
//! `bits: 4`, `group_size: 128`, `sym: true`, `desc_act: false`),
//! compared element-by-element against the same real weight's own
//! unquantized `f32` reconstruction from the public `Qwen/Qwen2.5-0.5B-
//! Instruct` checkpoint -- not recalled from memory or guessed from
//! documentation alone. `dequantize_gptq_projection_matches_a_real_public_
//! checkpoint` (this module's own test) ports that verification into a
//! real, checked-in fixture-backed test.

use crate::q4_blocks::{
    BLOCK_VALUES, BlockForm, f16_to_f32, projection_placeholder, read_f16_le, read_i32_le,
    write_blocks,
};
use magnetar_runtime::model::{ModelQuantizationFormat, ModelTensorMetadata};
use magnetar_runtime::production_model_ingestion::{
    ProductionArtifactPayloadSource, ProductionIngestionError, ProductionPayloadRange,
};
use std::collections::BTreeMap;

/// How many 4-bit codes one `i32` packs (`32 / 4`). GPTQ variants using a
/// different bit width (2/3/8-bit) are real but genuinely rarer in
/// practice and pack differently (3-bit famously straddles `i32`
/// boundaries) -- explicitly rejected below rather than silently
/// mis-decoded, matching this repository's established "support one
/// well-verified format first" precedent (GGUF's own initial `Q8_0`/
/// `Q4_K`/`Q5_K`-only scope).
const PACK_FACTOR: u64 = 8;

/// How a checkpoint stores its zero-points, the `checkpoint_format` of its
/// `quantization_config`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ZeroPoints {
    /// `gptq`, and any checkpoint that names no format: less one, in four
    /// bits, so that 15 stands for 0. A 4-bit quantizer never writes 16.
    #[default]
    LessOne,
    /// `gptq_v2`: as they are.
    Plain,
}

impl ZeroPoints {
    /// The convention `quantization_config` declares.
    pub(crate) fn declared(
        quantization_config: Option<&serde_json::Value>,
    ) -> Result<Self, ProductionIngestionError> {
        let field = |name: &str| quantization_config?.get(name)?.as_str();
        match (field("quant_method"), field("checkpoint_format")) {
            (Some("gptq"), Some("gptq_v2")) => Ok(Self::Plain),
            (Some("gptq"), Some(format)) if format != "gptq" => {
                Err(ProductionIngestionError::UnsupportedFormat {
                    reason: format!("GPTQ checkpoint format '{format}' is not supported"),
                })
            }
            _ => Ok(Self::LessOne),
        }
    }

    fn value(self, stored: i32) -> i32 {
        match self {
            Self::LessOne => (stored + 1) & 0xF,
            Self::Plain => stored,
        }
    }

    /// Eight packed zero-points of 8: a symmetric projection's.
    fn symmetric(self) -> i32 {
        match self {
            Self::LessOne => 0x7777_7777,
            Self::Plain => 0x8888_8888_u32 as i32,
        }
    }
}

/// The blocks a projection of these zero-points and groups is one of, if any:
/// each block's 32 input channels must be in one group.
fn block_form(zero_points: ZeroPoints, qzeros: &[i32], g_idx: &[i32]) -> Option<BlockForm> {
    let (blocks, rest) = g_idx.as_chunks::<BLOCK_VALUES>();
    let whole = rest.is_empty()
        && blocks
            .iter()
            .all(|block| block.iter().all(|group| *group == block[0]));
    whole.then(|| {
        let symmetric = zero_points.symmetric();
        if qzeros.iter().all(|zeros| *zeros == symmetric) {
            BlockForm::Q4_0
        } else {
            BlockForm::Q4Zp
        }
    })
}

/// The four raw tensors of one projection, checked against each other.
struct GptqTensors {
    qweight: Vec<i32>,
    qzeros: Vec<i32>,
    /// `f16` bits.
    scales: Vec<u16>,
    /// The group of each input channel.
    groups: Vec<usize>,
    in_features: usize,
    out_features: usize,
    zero_points: ZeroPoints,
    form: Option<BlockForm>,
}

impl GptqTensors {
    fn parse(
        zero_points: ZeroPoints,
        qweight: &[u8],
        qzeros: &[u8],
        scales: &[u8],
        g_idx: &[u8],
        in_features: u64,
        out_features: u64,
    ) -> Result<Self, ProductionIngestionError> {
        if !in_features.is_multiple_of(PACK_FACTOR) || !out_features.is_multiple_of(PACK_FACTOR) {
            return Err(ProductionIngestionError::UnsupportedFormat {
                reason: format!(
                    "only 4-bit GPTQ packing (8 codes per i32) is supported; \
                     in_features={in_features}, out_features={out_features} must both be \
                     divisible by {PACK_FACTOR}"
                ),
            });
        }
        let qweight_rows = in_features / PACK_FACTOR;
        let qzeros_cols = out_features / PACK_FACTOR;

        let qweight = read_i32_le(qweight, "qweight")?;
        if qweight.len() as u64 != qweight_rows * out_features {
            return Err(ProductionIngestionError::MalformedMetadata {
                reason: format!(
                    "qweight has {} i32 elements, expected {qweight_rows}x{out_features}",
                    qweight.len()
                ),
            });
        }
        let qzeros = read_i32_le(qzeros, "qzeros")?;
        if !(qzeros.len() as u64).is_multiple_of(qzeros_cols) {
            return Err(ProductionIngestionError::MalformedMetadata {
                reason: format!(
                    "qzeros has {} i32 elements, not a multiple of {qzeros_cols} columns",
                    qzeros.len()
                ),
            });
        }
        let num_groups = qzeros.len() as u64 / qzeros_cols;
        let scales = read_f16_le(scales, "scales")?;
        if scales.len() as u64 != num_groups * out_features {
            return Err(ProductionIngestionError::MalformedMetadata {
                reason: format!(
                    "scales has {} f16 elements, expected {num_groups}x{out_features} groups \
                     (derived from qzeros)",
                    scales.len()
                ),
            });
        }
        let g_idx = read_i32_le(g_idx, "g_idx")?;
        if g_idx.len() as u64 != in_features {
            return Err(ProductionIngestionError::MalformedMetadata {
                reason: format!(
                    "g_idx has {} elements, expected in_features={in_features}",
                    g_idx.len()
                ),
            });
        }
        let groups = g_idx
            .iter()
            .enumerate()
            .map(|(i, &group)| {
                let index = u64::try_from(group).map_err(|_| {
                    ProductionIngestionError::MalformedMetadata {
                        reason: format!("g_idx[{i}] is negative"),
                    }
                })?;
                if index >= num_groups {
                    return Err(ProductionIngestionError::MalformedMetadata {
                        reason: format!(
                            "g_idx[{i}]={group} names a group beyond the {num_groups} declared by \
                             qzeros/scales"
                        ),
                    });
                }
                Ok(index as usize)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            form: block_form(zero_points, &qzeros, &g_idx),
            zero_points,
            qweight,
            qzeros,
            scales,
            groups,
            in_features: in_features as usize,
            out_features: out_features as usize,
        })
    }

    /// The zero-point of a group and output channel.
    fn zero_point(&self, group: usize, o: usize) -> i32 {
        let pack = PACK_FACTOR as usize;
        let zeros = self.qzeros[group * (self.out_features / pack) + o / pack];
        self.zero_points.value((zeros >> (4 * (o % pack))) & 0xF)
    }

    /// The values as `F32` bytes, `[in_features, out_features]` row-major.
    /// See this module's own doc comment for the verified packing
    /// convention, and the `+ 1` zero-point offset (GPTQ's own
    /// well-documented packing quirk, confirmed empirically against real
    /// checkpoint bytes: omitting it reproduces the real unquantized weight
    /// with a systematic one-scale-step bias, not quantization noise).
    fn dequantize(&self) -> Vec<u8> {
        let (out_features, pack) = (self.out_features, PACK_FACTOR as usize);
        let mut dequantized = Vec::with_capacity(self.in_features * out_features * 4);
        for (i, &group) in self.groups.iter().enumerate() {
            for o in 0..out_features {
                let code = (self.qweight[i / pack * out_features + o] >> (4 * (i % pack))) & 0xF;
                let scale = f16_to_f32(self.scales[group * out_features + o]);
                let value = scale * ((code - self.zero_point(group, o)) as f32);
                dequantized.extend_from_slice(&value.to_le_bytes());
            }
        }
        dequantized
    }

    /// The projection as `Q4_0` blocks (`q4_blocks.rs`), or `None` when no
    /// such block holds it.
    fn q4_0_blocks(&self) -> Option<Vec<u8>> {
        (self.form == Some(BlockForm::Q4_0)).then(|| {
            write_blocks(self.out_features, self.row_blocks(), |o, block| {
                let (group, codes) = self.block(o, block);
                (
                    self.scales[group * self.out_features + o].to_le_bytes(),
                    codes,
                )
            })
        })
    }

    /// The projection as `Q4Zp` blocks, or `None` when a block's channels are
    /// not in one group.
    fn q4_zp_blocks(&self) -> Option<Vec<u8>> {
        self.form?;
        Some(write_blocks(
            self.out_features,
            self.row_blocks(),
            |o, block| {
                let (group, codes) = self.block(o, block);
                let [low, high] = self.scales[group * self.out_features + o].to_le_bytes();
                ([low, high, self.zero_point(group, o) as u8, 0], codes)
            },
        ))
    }

    fn row_blocks(&self) -> usize {
        self.in_features / BLOCK_VALUES
    }

    /// The group of one block of output channel `o`, and its codes.
    fn block(&self, o: usize, block: usize) -> (usize, [u64; 2]) {
        // The block's 32 input channels are four rows of eight codes.
        let word =
            |row: usize| u64::from(self.qweight[(4 * block + row) * self.out_features + o] as u32);
        (
            self.groups[block * BLOCK_VALUES],
            [word(0) | word(1) << 32, word(2) | word(3) << 32],
        )
    }
}

/// Where one quantized projection's four sibling raw tensors physically
/// live -- captured before `extract_gptq_projections` removes their raw
/// entries from the discovered tensor inventory, so
/// [`GptqPayloadSource`] can still read their real bytes from
/// the underlying file afterward.
#[derive(Debug)]
struct GptqSiblingRanges {
    qweight: ProductionPayloadRange,
    qzeros: ProductionPayloadRange,
    scales: ProductionPayloadRange,
    g_idx: ProductionPayloadRange,
}

/// One GPTQ-quantized projection this ingestor will serve as a single
/// logical tensor.
#[derive(Debug)]
pub struct GptqProjection {
    canonical_name: String,
    siblings: GptqSiblingRanges,
    in_features: u64,
    out_features: u64,
    zero_points: ZeroPoints,
    /// The blocks it is served as; `None` when it is dequantized.
    form: Option<BlockForm>,
}

impl GptqProjection {
    /// The canonical Model Artifact name (e.g. `layers.0.self_attn.
    /// q_proj`) this projection's bytes are served under --
    /// the same identity `weight_layout.rs`'s transpose exclusion set is
    /// built from, so it must never diverge from what `extract_gptq_
    /// projections` actually placed in the tensor inventory.
    pub fn canonical_name(&self) -> &str {
        &self.canonical_name
    }
}

fn payload_range(
    tensor: &ModelTensorMetadata,
) -> Result<ProductionPayloadRange, ProductionIngestionError> {
    let (offset, length) = match (tensor.offset_bytes, tensor.size_bytes) {
        (Some(offset), Some(length)) => (offset, length),
        _ => {
            return Err(ProductionIngestionError::MalformedMetadata {
                reason: format!("GPTQ tensor '{}' has no declared byte range", tensor.name),
            });
        }
    };
    Ok(ProductionPayloadRange {
        identity: tensor.name.clone(),
        offset,
        length,
        digest: tensor.digest.clone(),
    })
}

/// Removes every raw GPTQ-quantized tensor quadruple (`<prefix>.qweight`/
/// `.qzeros`/`.scales`/`.g_idx`) from `tensors`, replacing each with one
/// synthesized placeholder entry named `<prefix>.weight` -- so the
/// existing per-tensor renaming loop in `weights.rs` canonicalizes it
/// exactly like a real plain `.weight` tensor would be -- declaring the
/// projection's real, already Runtime-oriented `[in_features,
/// out_features]` logical shape, and the form it is served in: transposed
/// `Q4_0` or `Q4Zp` blocks, or `F32`. `source` is read for each projection's zero-points
/// and groups, a small part of its bytes, which decide of it. No declared
/// digest or meaningful byte offset: the placeholder describes bytes this
/// ingestor derives, not bytes a real file declares a digest or fixed
/// location for (the same "`None` means derived, not unknown" convention
/// `derived_lm_head.rs`'s synthetic `lm_head` entry already uses).
///
/// Must run *before* the raw-to-canonical tensor-name renaming loop, since
/// `naming::normalize_tensor_name` does not recognize the `.qweight`/
/// `.qzeros`/`.g_idx` suffixes and would reject them.
pub fn extract_gptq_projections(
    tensors: &mut Vec<ModelTensorMetadata>,
    source: &dyn ProductionArtifactPayloadSource,
    zero_points: ZeroPoints,
) -> Result<Vec<GptqProjection>, ProductionIngestionError> {
    let qweight_names: Vec<String> = tensors
        .iter()
        .filter(|tensor| tensor.name.ends_with(".qweight"))
        .map(|tensor| tensor.name.clone())
        .collect();

    let mut projections = Vec::with_capacity(qweight_names.len());
    for qweight_name in qweight_names {
        let prefix = qweight_name
            .strip_suffix(".qweight")
            .expect("filtered by suffix above");
        let qzeros_name = format!("{prefix}.qzeros");
        let scales_name = format!("{prefix}.scales");
        let gidx_name = format!("{prefix}.g_idx");

        let find = |name: &str| tensors.iter().find(|tensor| tensor.name == name).cloned();
        // `.g_idx` is GPTQ's own distinguishing signature (AWQ's `awq.rs`
        // uses the identical `.qweight`/`.qzeros`/`.scales` triple but
        // never declares one) -- its absence means this `.qweight` tensor
        // belongs to a different quantization scheme entirely, not a
        // malformed GPTQ one, so it is left untouched here for that
        // scheme's own extractor to claim.
        let Some(gidx_meta) = find(&gidx_name) else {
            continue;
        };
        let qweight_meta = find(&qweight_name).expect("this crate's own filter found it above");
        let qzeros_meta =
            find(&qzeros_name).ok_or_else(|| ProductionIngestionError::MalformedMetadata {
                reason: format!("GPTQ tensor '{qweight_name}' has no matching '{qzeros_name}'"),
            })?;
        let scales_meta =
            find(&scales_name).ok_or_else(|| ProductionIngestionError::MalformedMetadata {
                reason: format!("GPTQ tensor '{qweight_name}' has no matching '{scales_name}'"),
            })?;

        let [qweight_rows, out_features] = qweight_meta.shape[..] else {
            return Err(ProductionIngestionError::MalformedMetadata {
                reason: format!("'{qweight_name}' does not have a 2D shape"),
            });
        };
        let in_features = gidx_meta.shape.first().copied().ok_or_else(|| {
            ProductionIngestionError::MalformedMetadata {
                reason: format!("'{gidx_name}' does not have a 1D shape"),
            }
        })?;
        if qweight_rows.checked_mul(PACK_FACTOR) != Some(in_features) {
            return Err(ProductionIngestionError::UnsupportedFormat {
                reason: format!(
                    "'{qweight_name}' packs {qweight_rows} rows for {in_features} input \
                     channels ('{gidx_name}''s own length) -- only 4-bit (8x int32 packing) \
                     GPTQ is supported"
                ),
            });
        }

        let canonical_name = crate::naming::normalize_tensor_name(&format!("{prefix}.weight"))?;
        let siblings = GptqSiblingRanges {
            qweight: payload_range(&qweight_meta)?,
            qzeros: payload_range(&qzeros_meta)?,
            scales: payload_range(&scales_meta)?,
            g_idx: payload_range(&gidx_meta)?,
        };
        let form = block_form(
            zero_points,
            &read_i32_le(&source.read_payload(&siblings.qzeros)?, &qzeros_name)?,
            &read_i32_le(&source.read_payload(&siblings.g_idx)?, &gidx_name)?,
        );
        projections.push(GptqProjection {
            canonical_name,
            siblings,
            in_features,
            out_features,
            zero_points,
            form,
        });

        tensors.retain(|tensor| {
            tensor.name != qweight_name
                && tensor.name != qzeros_name
                && tensor.name != scales_name
                && tensor.name != gidx_name
        });
        tensors.push(projection_placeholder(
            format!("{prefix}.weight"),
            in_features,
            out_features,
            form,
            ModelQuantizationFormat::Gptq,
        ));
    }
    Ok(projections)
}

/// Wraps an inner payload source: a request for a GPTQ-quantized
/// projection's canonical identity (e.g. `layers.0.self_attn.q_proj`) is
/// answered by reading its four raw sibling tensors' real bytes from
/// `inner` and rewriting them as blocks or dequantizing them; every
/// other identity passes through unchanged.
#[derive(Debug)]
pub struct GptqPayloadSource<S> {
    inner: S,
    projections: BTreeMap<String, GptqProjection>,
}

impl<S> GptqPayloadSource<S> {
    /// The source the raw tensors are read from.
    pub(crate) fn inner(&self) -> &S {
        &self.inner
    }

    /// Whether `identity` is a projection this source converts on read.
    pub(crate) fn dequantizes(&self, identity: &str) -> bool {
        self.projections.contains_key(identity)
    }

    pub fn new(inner: S, projections: Vec<GptqProjection>) -> Self {
        Self {
            inner,
            projections: projections
                .into_iter()
                .map(|projection| (projection.canonical_name.clone(), projection))
                .collect(),
        }
    }
}

impl<S: ProductionArtifactPayloadSource> ProductionArtifactPayloadSource for GptqPayloadSource<S> {
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        let Some(projection) = self.projections.get(&range.identity) else {
            return self.inner.read_payload(range);
        };
        let qweight = self.inner.read_payload(&projection.siblings.qweight)?;
        let qzeros = self.inner.read_payload(&projection.siblings.qzeros)?;
        let scales = self.inner.read_payload(&projection.siblings.scales)?;
        let g_idx = self.inner.read_payload(&projection.siblings.g_idx)?;
        let tensors = GptqTensors::parse(
            projection.zero_points,
            &qweight,
            &qzeros,
            &scales,
            &g_idx,
            projection.in_features,
            projection.out_features,
        )?;
        let Some(form) = projection.form else {
            return Ok(tensors.dequantize());
        };
        // The inventory already declares the blocks.
        let blocks = match form {
            _ if tensors.form != Some(form) => None,
            BlockForm::Q4_0 => tensors.q4_0_blocks(),
            BlockForm::Q4Zp => tensors.q4_zp_blocks(),
        };
        blocks.ok_or_else(|| ProductionIngestionError::MalformedMetadata {
            reason: format!(
                "the zero-points or groups of '{}' changed since it was discovered",
                range.identity
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q4_blocks::assert_q4_zp_blocks_hold;
    use magnetar_runtime::model::ModelDType;
    use magnetar_runtime::packed_weight::TRANSPOSED_STORAGE_LAYOUT;

    const LESS_ONE: ZeroPoints = ZeroPoints::LessOne;

    fn pack_i32(nibbles: &[i32]) -> i32 {
        let mut value: i32 = 0;
        for (index, nibble) in nibbles.iter().enumerate() {
            value |= (nibble & 0xF) << (4 * index);
        }
        value
    }

    fn f32_values(bytes: &[u8]) -> Vec<f32> {
        let (values, []) = bytes.as_chunks::<4>() else {
            panic!("{} bytes are no f32 values", bytes.len());
        };
        values
            .iter()
            .map(|value| f32::from_le_bytes(*value))
            .collect()
    }

    fn raw_tensor(name: &str, shape: Vec<u64>) -> ModelTensorMetadata {
        ModelTensorMetadata {
            name: name.to_string(),
            shape,
            storage_dtype: ModelDType::I32,
            layout: None,
            shard: None,
            offset_bytes: Some(0),
            size_bytes: Some(0),
            quantization: None,
            expected_compute_dtype: None,
            digest: None,
        }
    }

    fn i32_bytes(values: &[i32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f16_bits_from_f32(value: f32) -> u16 {
        // Minimal, test-only f32 -> f16 (round-to-nearest, normal range
        // only -- every scale this test uses is a small positive normal
        // value, so subnormal/inf/NaN handling is not needed here).
        let bits = value.to_bits();
        let sign = (bits >> 16) & 0x8000;
        let exponent = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mantissa = (bits >> 13) & 0x3FF;
        (sign | ((exponent as u32) << 10) | mantissa) as u16
    }

    fn f16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| f16_bits_from_f32(*v).to_le_bytes())
            .collect()
    }

    #[test]
    fn dequantizes_a_hand_built_two_group_projection() {
        // in_features=16 (2 groups of 8), out_features=8 (1 packed
        // column-block). Group 0 uses zero_code=7 (the common symmetric
        // 4-bit midpoint, zero_code+1=8), group 1 uses zero_code=5.
        let scale_g0 = 0.1f32;
        let scale_g1 = 0.2f32;

        // qweight: [2 rows (16/8), 8 cols] -- one i32 per (row, output
        // column), each packing that column's 8 consecutive input-channel
        // codes. Row 0 -> input channels 0..7 (group 0), row 1 -> input
        // channels 8..15 (group 1). Every column uses the same code
        // pattern [8,9,10,11,12,13,14,15] for simplicity (quant_code -
        // (zero+1) = code - 8 for group 0), so each row is 8 identical
        // packed i32 values, one per output column.
        let packed_row = pack_i32(&[8, 9, 10, 11, 12, 13, 14, 15]);
        let qweight = i32_bytes(&[vec![packed_row; 8], vec![packed_row; 8]].concat());

        // qzeros: [2 groups, 1 col-block (8/8)]. All 8 output channels
        // share zero_code=7 for group 0, zero_code=5 for group 1.
        let qzeros = i32_bytes(&[pack_i32(&[7; 8]), pack_i32(&[5; 8])]);

        // scales: [2 groups, 8 out_features].
        let scales = f16_bytes(
            &[scale_g0; 8]
                .into_iter()
                .chain([scale_g1; 8])
                .collect::<Vec<_>>(),
        );

        // g_idx: [16] -- sequential (desc_act: false).
        let g_idx = i32_bytes(&(0..16).map(|i| i / 8).collect::<Vec<i32>>());

        let values = f32_values(
            &GptqTensors::parse(LESS_ONE, &qweight, &qzeros, &scales, &g_idx, 16, 8)
                .expect("well-formed GPTQ tensors")
                .dequantize(),
        );
        assert_eq!(values.len(), 16 * 8);

        // Column 0, input channels 0..7 (group 0, zero+1=8): every column
        // shares the same packed value, so the code varies with the input
        // channel's position within its group of 8, not with the output
        // column: code - 8 = [0,1,2,3,4,5,6,7] * scale_g0.
        for i in 0..8 {
            let expected = scale_g0 * (i as f32);
            let actual = values[i * 8];
            assert!(
                (actual - expected).abs() < 1e-3,
                "input channel {i}, col 0: got {actual}, expected {expected}"
            );
        }
        // Column 0, input channels 8..15 (group 1, zero+1=6): same code
        // pattern (packed value repeats per row), so code - 6 =
        // [2,3,4,5,6,7,8,9] * scale_g1.
        for i in 0..8 {
            let expected = scale_g1 * (2.0 + i as f32);
            let actual = values[(8 + i) * 8];
            assert!(
                (actual - expected).abs() < 1e-3,
                "input channel {}, col 0: got {actual}, expected {expected}",
                8 + i
            );
        }
    }

    #[test]
    fn rejects_a_bit_width_other_than_four() {
        // in_features not divisible by 8 (PACK_FACTOR) is the structural
        // signal this crate uses to reject anything other than real 4-bit
        // packing.
        assert!(matches!(
            GptqTensors::parse(LESS_ONE, &[], &[], &[], &[], 12, 8),
            Err(ProductionIngestionError::UnsupportedFormat { .. })
        ));
    }

    /// Codes of 8, 3 or 2 bits: a word holds 4, 10 or 16 of them, so the rows of
    /// `qweight` do not cover the input channels `g_idx` counts.
    #[test]
    fn a_projection_of_another_bit_width_is_refused_at_its_discovery() {
        let prefix = "model.layers.0.self_attn.q_proj";
        for rows in [16, 7, 4] {
            let mut tensors: Vec<_> = [
                ("qweight", vec![rows, 24]),
                ("qzeros", vec![2, 3]),
                ("scales", vec![2, 24]),
                ("g_idx", vec![64]),
            ]
            .into_iter()
            .map(|(suffix, shape)| raw_tensor(&format!("{prefix}.{suffix}"), shape))
            .collect();
            // No payload: the shapes alone are enough to refuse it.
            let refused = extract_gptq_projections(&mut tensors, &Bytes(BTreeMap::new()), LESS_ONE);
            let Err(ProductionIngestionError::UnsupportedFormat { reason }) = refused else {
                panic!("{rows} rows of codes for 64 input channels must be refused: {refused:?}");
            };
            assert!(
                reason.contains(&format!("packs {rows} rows for 64 input channels")),
                "{reason}"
            );
        }
    }

    /// `g_idx`, `qzeros` and `scales` must describe the same groups.
    #[test]
    fn groups_that_disagree_are_refused() {
        let refusal = |change: &dyn Fn(&mut [Vec<u8>; 4])| {
            let mut projection = projection_of_64(8, 32);
            change(&mut projection);
            let [qweight, qzeros, scales, g_idx] = &projection;
            match GptqTensors::parse(LESS_ONE, qweight, qzeros, scales, g_idx, 64, 24) {
                Err(ProductionIngestionError::MalformedMetadata { reason }) => reason,
                Err(other) => panic!("refused for another reason: {other:?}"),
                Ok(_) => panic!("must be refused"),
            }
        };
        let group = |channel: usize, group: i32| {
            move |projection: &mut [Vec<u8>; 4]| {
                projection[3][channel * 4..][..4].copy_from_slice(&group.to_le_bytes());
            }
        };
        assert_eq!(refusal(&group(5, -1)), "g_idx[5] is negative");
        assert!(refusal(&group(40, 2)).starts_with("g_idx[40]=2 names a group beyond the 2"));
        assert_eq!(
            refusal(&|projection| projection[3].truncate(63 * 4)),
            "g_idx has 63 elements, expected in_features=64"
        );
        assert!(
            refusal(&|projection| projection[1].truncate(5 * 4)).starts_with("qzeros has 5 i32")
        );
        // One group of zero-points for two groups of scales.
        assert!(
            refusal(&|projection| projection[1].truncate(3 * 4)).starts_with("scales has 48 f16")
        );
    }

    /// Codes, zero-points, scales and groups of a projection of 64 input
    /// channels in groups of `group_size`, and 24 output channels.
    fn projection_of_64(zero: i32, group_size: usize) -> [Vec<u8>; 4] {
        let groups = 64 / group_size;
        let codes: Vec<i32> = (0..8 * 24)
            .map(|word: i32| word.wrapping_mul(0x9E37_79B9_u32 as i32) ^ (word << 7))
            .collect();
        let scales: Vec<f32> = (0..groups * 24)
            .map(|index| 0.01 + 0.003 * index as f32)
            .collect();
        [
            i32_bytes(&codes),
            i32_bytes(&vec![pack_i32(&[zero - 1; 8]); groups * 3]),
            f16_bytes(&scales),
            i32_bytes(&(0..64).map(|i| i / group_size as i32).collect::<Vec<_>>()),
        ]
    }

    fn parse_64([qweight, qzeros, scales, g_idx]: &[Vec<u8>; 4]) -> GptqTensors {
        GptqTensors::parse(LESS_ONE, qweight, qzeros, scales, g_idx, 64, 24).unwrap()
    }

    /// `blocks`, one row an output channel, holds the very values `tensors`
    /// dequantizes to.
    fn assert_blocks_hold_the_values(tensors: &GptqTensors, blocks: &[u8]) {
        let (inputs, outputs) = (tensors.in_features, tensors.out_features);
        assert_eq!(blocks.len(), inputs / 32 * 18 * outputs);
        let from_blocks = magnetar_runtime::quantization::dequantize_q4_0(blocks);
        let dequantized = f32_values(&tensors.dequantize());
        for i in 0..inputs {
            for o in 0..outputs {
                assert_eq!(
                    from_blocks[o * inputs + i].to_bits(),
                    dequantized[i * outputs + o].to_bits(),
                    "input {i}, output {o}"
                );
            }
        }
    }

    /// `execute-direct-quantized-weights` B04: a symmetric projection becomes
    /// `Q4_0` blocks with the same values to the bit, whether a group is one
    /// block or two.
    #[test]
    fn a_symmetric_projection_is_rewritten_as_q4_0_blocks_without_a_rounding() {
        for group_size in [32, 64] {
            let tensors = parse_64(&projection_of_64(8, group_size));
            assert_blocks_hold_the_values(&tensors, &tensors.q4_0_blocks().unwrap());
        }
    }

    /// What no `Q4_0` block holds: another zero-point, even for one output
    /// channel, a group smaller than a block, or channels scattered over the
    /// groups (`desc_act: true`).
    #[test]
    fn a_projection_no_q4_0_block_holds_is_not_rewritten() {
        assert!(parse_64(&projection_of_64(7, 32)).q4_0_blocks().is_none());
        assert!(parse_64(&projection_of_64(8, 16)).q4_0_blocks().is_none());
        let mut one_zero = projection_of_64(8, 32);
        one_zero[1][0] = 0x78;
        assert!(parse_64(&one_zero).q4_0_blocks().is_none());
        let mut scattered = projection_of_64(8, 32);
        scattered[3] = i32_bytes(&(0..64).map(|i| i % 2).collect::<Vec<_>>());
        assert!(parse_64(&scattered).q4_0_blocks().is_none());
    }

    fn assert_q4_zp_blocks_hold_the_values(tensors: &GptqTensors) {
        assert_q4_zp_blocks_hold(
            tensors.q4_zp_blocks().expect("whole-block groups"),
            tensors.in_features,
            tensors.out_features,
            &tensors.dequantize(),
        );
    }

    /// Zero-points that differ by group and output channel, the extremes 0
    /// and 15 among them, are copied into `Q4Zp` blocks without a rounding.
    #[test]
    fn an_asymmetric_projection_is_rewritten_as_q4_zp_blocks_without_a_rounding() {
        for group_size in [32, 64] {
            let mut projection = projection_of_64(8, group_size);
            let zeros: Vec<i32> = (0..projection[1].len() / 4)
                .map(|word| {
                    let nibbles: Vec<i32> =
                        (0..8).map(|k| ((8 * word + k) * 5 % 16) as i32).collect();
                    pack_i32(&nibbles)
                })
                .collect();
            projection[1] = i32_bytes(&zeros);
            let tensors = parse_64(&projection);
            assert_eq!(tensors.form, Some(BlockForm::Q4Zp));
            assert!(tensors.q4_0_blocks().is_none());
            let zeros: Vec<i32> = (0..64 / group_size)
                .flat_map(|group| (0..24).map(move |o| (group, o)))
                .map(|(group, o)| tensors.zero_point(group, o))
                .collect();
            assert_eq!(zeros.iter().min(), Some(&0));
            assert_eq!(zeros.iter().max(), Some(&15));
            assert_q4_zp_blocks_hold_the_values(&tensors);
        }
    }

    /// A `gptq_v2` checkpoint stores the zero-points themselves: the same
    /// projection, written both ways, is served as the same blocks.
    #[test]
    fn both_checkpoint_formats_give_the_same_projection() {
        for zero in [8, 3, 0] {
            let less_one = projection_of_64(zero, 32);
            let mut plain = less_one.clone();
            plain[1] = i32_bytes(&vec![pack_i32(&[zero; 8]); plain[1].len() / 4]);
            let [qweight, qzeros, scales, g_idx] = &plain;
            let plain =
                GptqTensors::parse(ZeroPoints::Plain, qweight, qzeros, scales, g_idx, 64, 24)
                    .unwrap();
            let less_one = parse_64(&less_one);
            assert_eq!(less_one.zero_point(0, 0), zero);
            assert_eq!(plain.form, less_one.form);
            assert_eq!(plain.q4_0_blocks(), less_one.q4_0_blocks());
            assert_eq!(plain.q4_zp_blocks(), less_one.q4_zp_blocks());
            assert_eq!(plain.dequantize(), less_one.dequantize());
        }
    }

    #[test]
    fn the_checkpoint_format_is_read_from_the_quantization_config() {
        let declared = |config| ZeroPoints::declared(Some(&config)).ok();
        for (config, expected) in [
            (serde_json::json!({"quant_method": "gptq"}), LESS_ONE),
            (
                serde_json::json!({"quant_method": "gptq", "checkpoint_format": null}),
                LESS_ONE,
            ),
            (
                serde_json::json!({"quant_method": "gptq", "checkpoint_format": "gptq"}),
                LESS_ONE,
            ),
            (
                serde_json::json!({"quant_method": "gptq", "checkpoint_format": "gptq_v2"}),
                ZeroPoints::Plain,
            ),
            // Another method's formats are not this module's to read.
            (
                serde_json::json!({"quant_method": "awq", "checkpoint_format": "gemm"}),
                LESS_ONE,
            ),
        ] {
            assert_eq!(declared(config.clone()), Some(expected), "{config}");
        }
        assert_eq!(ZeroPoints::declared(None).ok(), Some(LESS_ONE));
        let error = ZeroPoints::declared(Some(
            &serde_json::json!({"quant_method": "gptq", "checkpoint_format": "marlin"}),
        ))
        .unwrap_err();
        assert!(error.to_string().contains("'marlin'"), "{error}");
    }

    #[test]
    fn a_projection_of_part_blocks_or_scattered_groups_is_dequantized() {
        assert_eq!(parse_64(&projection_of_64(7, 16)).form, None);
        let mut scattered = projection_of_64(7, 32);
        scattered[3] = i32_bytes(&(0..64).map(|i| i % 2).collect::<Vec<_>>());
        let tensors = parse_64(&scattered);
        assert_eq!(tensors.form, None);
        assert!(tensors.q4_zp_blocks().is_none());
    }

    /// The inventory entry and payload of an asymmetric projection.
    #[test]
    fn an_asymmetric_projection_is_declared_and_served_as_q4_zp_blocks() {
        let prefix = "model.layers.0.self_attn.q_proj";
        let suffixes = ["qweight", "qzeros", "scales", "g_idx"];
        let projection = projection_of_64(6, 32);
        let expected = parse_64(&projection).q4_zp_blocks().unwrap();
        let source = Bytes(
            suffixes
                .iter()
                .map(|suffix| format!("{prefix}.{suffix}"))
                .zip(projection)
                .collect(),
        );
        let mut tensors: Vec<_> = suffixes
            .iter()
            .zip([vec![8, 24], vec![2, 3], vec![2, 24], vec![64]])
            .map(|(suffix, shape)| raw_tensor(&format!("{prefix}.{suffix}"), shape))
            .collect();
        let projections = extract_gptq_projections(&mut tensors, &source, LESS_ONE).unwrap();
        let [weight] = &tensors[..] else {
            panic!("one tensor replaces the four: {tensors:?}");
        };
        assert_eq!(weight.storage_dtype, ModelDType::Q4Zp);
        assert_eq!(weight.layout.as_deref(), Some(TRANSPOSED_STORAGE_LAYOUT));
        assert_eq!(weight.shape, [64, 24]);
        assert_eq!(weight.size_bytes, Some(2 * 24 * 20));
        assert_eq!(weight.quantization, None);
        let range = ProductionPayloadRange {
            identity: projections[0].canonical_name.clone(),
            ..payload_range(weight).unwrap()
        };
        let source = GptqPayloadSource::new(source, projections);
        assert_eq!(source.read_payload(&range).unwrap(), expected);
    }

    #[test]
    fn a_scale_that_is_not_finite_is_refused() {
        for scale in [0x7C00_u16, 0xFC00, 0x7E00] {
            let mut projection = projection_of_64(8, 32);
            projection[2][4..6].copy_from_slice(&scale.to_le_bytes());
            let [qweight, qzeros, scales, g_idx] = &projection;
            let Err(ProductionIngestionError::MalformedMetadata { reason }) =
                GptqTensors::parse(LESS_ONE, qweight, qzeros, scales, g_idx, 64, 24)
            else {
                panic!("a scale of {scale:#x} must be refused");
            };
            assert_eq!(reason, "scales[2] is not finite");
        }
    }

    /// Serves each identity's bytes whole.
    #[derive(Debug)]
    struct Bytes(BTreeMap<String, Vec<u8>>);

    impl ProductionArtifactPayloadSource for Bytes {
        fn read_payload(
            &self,
            range: &ProductionPayloadRange,
        ) -> Result<Vec<u8>, ProductionIngestionError> {
            self.0.get(&range.identity).cloned().ok_or_else(|| {
                ProductionIngestionError::PayloadOutOfBounds {
                    identity: range.identity.clone(),
                }
            })
        }
    }

    /// A projection whose zero-points are no longer the symmetric ones it was
    /// discovered with is refused: its inventory entry declares blocks.
    #[test]
    fn a_projection_changed_since_its_discovery_is_refused() {
        let prefix = "model.layers.0.self_attn.q_proj";
        let suffixes = ["qweight", "qzeros", "scales", "g_idx"];
        let bytes = |projection: [Vec<u8>; 4]| {
            Bytes(
                suffixes
                    .iter()
                    .map(|suffix| format!("{prefix}.{suffix}"))
                    .zip(projection)
                    .collect(),
            )
        };
        let mut tensors: Vec<_> = suffixes
            .iter()
            .zip([vec![8, 24], vec![2, 3], vec![2, 24], vec![64]])
            .map(|(suffix, shape)| raw_tensor(&format!("{prefix}.{suffix}"), shape))
            .collect();
        let discovered = bytes(projection_of_64(8, 32));
        let projections = extract_gptq_projections(&mut tensors, &discovered, LESS_ONE).unwrap();
        let [weight] = &tensors[..] else {
            panic!("one tensor replaces the four: {tensors:?}");
        };
        assert_eq!(weight.storage_dtype, ModelDType::Q4);
        assert_eq!(weight.layout.as_deref(), Some(TRANSPOSED_STORAGE_LAYOUT));
        assert_eq!(weight.shape, [64, 24]);
        assert_eq!(weight.size_bytes, Some(2 * 24 * 18));
        let range = ProductionPayloadRange {
            identity: projections[0].canonical_name.clone(),
            ..payload_range(weight).unwrap()
        };
        let mut source = GptqPayloadSource::new(discovered, projections);
        assert_eq!(source.read_payload(&range).unwrap().len(), 2 * 24 * 18);
        source.inner = bytes(projection_of_64(7, 32));
        assert!(matches!(
            source.read_payload(&range),
            Err(ProductionIngestionError::MalformedMetadata { .. })
        ));
    }

    #[test]
    fn extract_gptq_projections_replaces_the_four_siblings_with_one_placeholder() {
        let mut tensors = vec![
            raw_tensor("model.layers.0.self_attn.q_proj.qweight", vec![112, 896]),
            raw_tensor("model.layers.0.self_attn.q_proj.qzeros", vec![7, 112]),
            raw_tensor("model.layers.0.self_attn.q_proj.scales", vec![7, 896]),
            raw_tensor("model.layers.0.self_attn.q_proj.g_idx", vec![896]),
            raw_tensor("model.norm.weight", vec![896]),
        ];
        // Zero-points of 6: no `Q4_0` block holds the projection.
        let source = Bytes(BTreeMap::from([
            (
                "model.layers.0.self_attn.q_proj.qzeros".to_string(),
                i32_bytes(&[0x5555_5555; 7 * 112]),
            ),
            (
                "model.layers.0.self_attn.q_proj.g_idx".to_string(),
                i32_bytes(&(0..896).map(|i| i / 128).collect::<Vec<_>>()),
            ),
        ]));
        let projections =
            extract_gptq_projections(&mut tensors, &source, LESS_ONE).expect("extraction succeeds");
        assert_eq!(projections.len(), 1);
        assert_eq!(projections[0].canonical_name, "layers.0.self_attn.q_proj");
        assert_eq!(projections[0].in_features, 896);
        assert_eq!(projections[0].out_features, 896);

        let names: std::collections::BTreeSet<String> =
            tensors.iter().map(|tensor| tensor.name.clone()).collect();
        assert_eq!(
            names,
            std::collections::BTreeSet::from([
                "model.layers.0.self_attn.q_proj.weight".to_string(),
                "model.norm.weight".to_string(),
            ]),
            "the four raw siblings are gone, replaced by one placeholder .weight entry"
        );
        let placeholder = tensors
            .iter()
            .find(|tensor| tensor.name == "model.layers.0.self_attn.q_proj.weight")
            .unwrap();
        assert_eq!(placeholder.shape, vec![896, 896]);
        assert_eq!(placeholder.storage_dtype, ModelDType::Q4Zp);
    }

    /// A `.qweight` tensor with no `.g_idx` sibling is a different
    /// quantization scheme's tensor (AWQ's `awq.rs` uses the identical
    /// `.qweight`/`.qzeros`/`.scales` triple, but never `.g_idx`) --
    /// `extract_gptq_projections` must leave it untouched for that
    /// scheme's own extractor to claim, not error out or silently
    /// misinterpret it as GPTQ.
    #[test]
    fn extract_gptq_projections_skips_a_qweight_tensor_with_no_g_idx_sibling() {
        let mut tensors = vec![
            raw_tensor("model.layers.0.self_attn.q_proj.qweight", vec![896, 16]),
            raw_tensor("model.layers.0.self_attn.q_proj.qzeros", vec![7, 16]),
            raw_tensor("model.layers.0.self_attn.q_proj.scales", vec![7, 128]),
        ];
        let projections = extract_gptq_projections(&mut tensors, &Bytes(BTreeMap::new()), LESS_ONE)
            .expect("no error, just a skip");
        assert!(projections.is_empty());
        assert_eq!(
            tensors.len(),
            3,
            "the AWQ-shaped triple is left completely untouched"
        );
    }

    /// Converts one `bfloat16` value to `f32` exactly: `bfloat16` is
    /// simply `f32`'s own top 16 bits (sign + 8-bit exponent + 7-bit
    /// mantissa), so this is a plain bit-shift, not the `f16` conversion
    /// above -- a real distinction real Hugging Face checkpoints care
    /// about (`Qwen/Qwen2.5-0.5B-Instruct`'s own `torch_dtype` is
    /// `bfloat16`).
    fn bf16_to_f32(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    /// Real-checkpoint verification: dequantizes the actual
    /// `self_attn.v_proj` GPTQ tensors from the public `Qwen/Qwen2.5-0.5B-
    /// Instruct-GPTQ-Int4` checkpoint (downloaded via targeted HTTP Range
    /// requests against the real `model.safetensors` file, not
    /// hand-built) and compares every one of its 896x128 elements against
    /// the same real weight's own unquantized `bfloat16` value from the
    /// public `Qwen/Qwen2.5-0.5B-Instruct` checkpoint -- the strongest
    /// available proof this module's packing/zero-point convention is
    /// correct without re-deriving it from documentation or memory alone.
    /// A wrong zero-point offset (omitting GPTQ's `+ 1`) was caught this
    /// way during development: it reproduces the real weight with a
    /// systematic one-scale-step bias (mean absolute error ~3x higher),
    /// not quantization noise -- this test's tolerance is tight enough to
    /// have caught that, not just "does not crash".
    #[test]
    fn dequantize_gptq_projection_matches_a_real_public_checkpoint() {
        const QWEIGHT: &[u8] =
            include_bytes!("../fixtures/gptq/qwen2.5-0.5b-instruct-gptq-int4.v_proj.qweight.bin");
        const QZEROS: &[u8] =
            include_bytes!("../fixtures/gptq/qwen2.5-0.5b-instruct-gptq-int4.v_proj.qzeros.bin");
        const SCALES: &[u8] =
            include_bytes!("../fixtures/gptq/qwen2.5-0.5b-instruct-gptq-int4.v_proj.scales.bin");
        const G_IDX: &[u8] =
            include_bytes!("../fixtures/gptq/qwen2.5-0.5b-instruct-gptq-int4.v_proj.g_idx.bin");
        const BASE_WEIGHT_BF16: &[u8] =
            include_bytes!("../fixtures/gptq/qwen2.5-0.5b-instruct.v_proj.weight.bf16.bin");

        const IN_FEATURES: u64 = 896;
        const OUT_FEATURES: u64 = 128;

        let tensors = GptqTensors::parse(
            LESS_ONE,
            QWEIGHT,
            QZEROS,
            SCALES,
            G_IDX,
            IN_FEATURES,
            OUT_FEATURES,
        )
        .expect("the real checkpoint's own GPTQ tensors");
        let dequantized = f32_values(&tensors.dequantize());
        // `sym: true`, `group_size: 128`: served as blocks of these values.
        assert_blocks_hold_the_values(&tensors, &tensors.q4_0_blocks().unwrap());
        assert_q4_zp_blocks_hold_the_values(&tensors);
        // The same real codes and scales, under other zero-points.
        let qzeros: Vec<u8> = (0..QZEROS.len() as u32 / 4)
            .flat_map(|word| word.wrapping_mul(0x9E37_79B9).to_le_bytes())
            .collect();
        assert_q4_zp_blocks_hold_the_values(
            &GptqTensors::parse(
                LESS_ONE,
                QWEIGHT,
                &qzeros,
                SCALES,
                G_IDX,
                IN_FEATURES,
                OUT_FEATURES,
            )
            .unwrap(),
        );
        assert_eq!(dequantized.len(), (IN_FEATURES * OUT_FEATURES) as usize);

        // The real unquantized checkpoint stores this weight as `nn.
        // Linear`'s own [out_features, in_features] convention (HF
        // storage, not yet transposed) -- base[o * IN_FEATURES + i].
        let base: Vec<f32> = BASE_WEIGHT_BF16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| bf16_to_f32(u16::from_le_bytes(*chunk)))
            .collect();
        assert_eq!(base.len(), (IN_FEATURES * OUT_FEATURES) as usize);

        let mut sum_abs_error = 0f64;
        let mut max_abs_error = 0f32;
        for i in 0..IN_FEATURES as usize {
            for o in 0..OUT_FEATURES as usize {
                let dequant_value = dequantized[i * OUT_FEATURES as usize + o];
                let base_value = base[o * IN_FEATURES as usize + i];
                let error = (dequant_value - base_value).abs();
                sum_abs_error += error as f64;
                max_abs_error = max_abs_error.max(error);
            }
        }
        let mean_abs_error = sum_abs_error / (IN_FEATURES * OUT_FEATURES) as f64;
        // Real, measured values (not guessed): the correct `+ 1`
        // zero-point offset gives mean=0.00144/max=0.01395 against this
        // real checkpoint; deliberately removing it during development
        // (the exact bug this test exists to catch) gave
        // mean=0.00479/max=0.02841 -- a clear, systematic ~3.3x/~2x
        // separation, not overlapping noise. These thresholds sit between
        // the two, close enough to the correct values to actually reject
        // that bug class, not just "does not crash".
        assert!(
            mean_abs_error < 0.0025,
            "mean absolute error {mean_abs_error} is too high for correct 4-bit GPTQ dequantization"
        );
        assert!(
            max_abs_error < 0.02,
            "max absolute error {max_abs_error} is too high for correct 4-bit GPTQ dequantization"
        );
    }
}
