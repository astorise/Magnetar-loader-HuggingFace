//! Bounded Mamba-3 tensor adaptation for the pinned Olala mini checkpoint.
//!
//! The caller must authenticate the checkpoint and use the same inspected
//! inventory and payload source. This helper maps only mixer tensors; it is
//! not a complete checkpoint ingestor or a claim of model support.

use magnetar_runtime::model::{ModelDType, ModelTensorMetadata};
use magnetar_runtime::production_model_ingestion::{
    ProductionArtifactPayloadSource, ProductionIngestionError, ProductionPayloadRange,
};
use magnetar_runtime::tensor::HostTensor;
use sha2::{Digest, Sha256};

/// SHA-256 of `config.json` at Olala's immutable b40f8165 revision.
pub const PINNED_MINI_CONFIG_SHA256: &str =
    "f2668c0a369eeb2285e21edb46dd6307c32d55aaaefa985a1abf0eeb73dbd8e3";

pub(crate) const LAYOUT: &[u8] = b"MMMMVMMMMVMMMMVMMMMVMMMMVMMMMVMMMMVM";
const MAX_ELEMENTS: u64 = 67_108_864;
const HIDDEN: u64 = 1536;
const HEADS: u64 = 48;
const RANK: u64 = 4;
const HEAD_DIM: u64 = 64;
const STATE_DIM: u64 = 128;
const PROJECTION: u64 = 6288;
const DYNAMIC: u64 = 1056;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Transform {
    Identity,
    Transpose,
    SwapHeadAndRank,
}

/// A checked source tensor and the graph-facing F32 tensor it becomes.
///
/// The plan does not authenticate bytes. Use the same authorized inventory
/// and payload source; indexed checkpoints also require trusted shard digests.
#[derive(Clone, Debug)]
pub struct OlalaMambaWeightPlan {
    logical_name: String,
    checkpoint_shape: Vec<u64>,
    operator_shape: Vec<u64>,
    dtype: ModelDType,
    transform: Transform,
    range: ProductionPayloadRange,
}

impl OlalaMambaWeightPlan {
    /// Name of the graph weight expected by the Olala Component.
    pub fn logical_name(&self) -> &str {
        &self.logical_name
    }

    pub fn checkpoint_name(&self) -> &str {
        &self.range.identity
    }

    pub fn checkpoint_shape(&self) -> &[u64] {
        &self.checkpoint_shape
    }

    pub fn operator_shape(&self) -> &[u64] {
        &self.operator_shape
    }

    pub fn storage_dtype(&self) -> ModelDType {
        self.dtype
    }

    /// Decode one tensor and convert it to the portable mixer's F32 layout.
    /// The source remains responsible for checking authorized digests.
    pub fn read_f32<S: ProductionArtifactPayloadSource + ?Sized>(
        &self,
        source: &S,
    ) -> Result<HostTensor, ProductionIngestionError> {
        let width = match self.dtype {
            ModelDType::Bf16 => 2usize,
            ModelDType::F32 => 4usize,
            _ => return Err(invalid("unsupported Olala storage dtype")),
        };
        let count = self
            .checkpoint_shape
            .iter()
            .try_fold(1u64, |count, &dim| {
                count
                    .checked_mul(dim)
                    .filter(|&value| dim > 0 && value <= MAX_ELEMENTS)
            })
            .filter(|_| !self.checkpoint_shape.is_empty())
            .ok_or_else(|| invalid("invalid Olala tensor shape"))?;
        let count = usize::try_from(count).map_err(|_| invalid("Olala tensor is too large"))?;
        let expected = count
            .checked_mul(width)
            .ok_or_else(|| invalid("Olala tensor length overflow"))?;
        if u64::try_from(expected).ok() != Some(self.range.length) {
            return Err(invalid("Olala tensor range has an invalid length"));
        }
        let (first, second, trailing) = match self.transform {
            Transform::Identity if self.checkpoint_shape == self.operator_shape => (0, 0, 0),
            Transform::Transpose => match self.checkpoint_shape.as_slice() {
                [rows, cols] if self.operator_shape == [*cols, *rows] => (
                    usize::try_from(*rows).map_err(|_| invalid("matrix is too large"))?,
                    usize::try_from(*cols).map_err(|_| invalid("matrix is too large"))?,
                    0,
                ),
                _ => return Err(invalid("invalid Olala projection shape")),
            },
            Transform::SwapHeadAndRank => match self.checkpoint_shape.as_slice() {
                [heads, rank, width] if self.operator_shape == [*rank, *heads, *width] => (
                    usize::try_from(*heads).map_err(|_| invalid("head count is too large"))?,
                    usize::try_from(*rank).map_err(|_| invalid("rank is too large"))?,
                    usize::try_from(*width).map_err(|_| invalid("width is too large"))?,
                ),
                _ => return Err(invalid("invalid Olala head/rank shape")),
            },
            _ => return Err(invalid("invalid Olala tensor transform")),
        };
        let bytes = source.read_payload(&self.range)?;
        if bytes.len() != expected {
            return Err(invalid("Olala tensor payload has an invalid length"));
        }
        let mut values = vec![0f32; count];
        for (index, chunk) in bytes.chunks_exact(width).enumerate() {
            let value = match self.dtype {
                ModelDType::Bf16 => {
                    f32::from_bits(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16)
                }
                ModelDType::F32 => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                _ => unreachable!(),
            };
            if !value.is_finite() {
                return Err(invalid("Olala tensor contains a non-finite value"));
            }
            let target = match self.transform {
                Transform::Identity => index,
                Transform::Transpose => (index % second) * first + index / second,
                Transform::SwapHeadAndRank => {
                    let head = index / (second * trailing);
                    let rank = (index / trailing) % second;
                    (rank * first + head) * trailing + index % trailing
                }
            };
            values[target] = value;
        }
        HostTensor::new(self.operator_shape.clone(), values)
            .map_err(|error| invalid(format!("invalid Olala tensor: {error}")))
    }
}

/// Validate the eleven mixer tensors for one layer of the exact pinned mini
/// configuration and return plans in the portable Component's input order.
/// Other tensors are not checked and generic Olala ingestion remains disabled.
pub fn plan_pinned_mini_mamba_weights(
    config: &[u8],
    inventory: &[ModelTensorMetadata],
    layer: usize,
) -> Result<Vec<OlalaMambaWeightPlan>, ProductionIngestionError> {
    require_pinned_mini_config(config)?;
    if LAYOUT.get(layer) != Some(&b'M') {
        return Err(ProductionIngestionError::UnsupportedFormat {
            reason: format!("layer {layer} is not a pinned mini Mamba-3 layer"),
        });
    }
    let matrix = |name, logical, width| {
        (
            name,
            logical,
            ModelDType::Bf16,
            vec![width, HIDDEN],
            vec![HIDDEN, width],
            Transform::Transpose,
        )
    };
    let vector = |name, logical, dtype, width| {
        (
            name,
            logical,
            dtype,
            vec![width],
            vec![width],
            Transform::Identity,
        )
    };
    let ranked = |name, logical, width| {
        (
            name,
            logical,
            ModelDType::F32,
            vec![HEADS, RANK, width],
            vec![RANK, HEADS, width],
            Transform::SwapHeadAndRank,
        )
    };
    let rules = [
        matrix("in_proj.weight", "in_proj", PROJECTION),
        matrix("in_proj_dyn.weight", "in_proj_dyn", DYNAMIC),
        vector("dt_bias", "dt_bias", ModelDType::F32, HEADS),
        vector("B_norm.norm.weight", "b_norm", ModelDType::Bf16, STATE_DIM),
        vector("C_norm.norm.weight", "c_norm", ModelDType::Bf16, STATE_DIM),
        ranked("C_bias", "q_bias", STATE_DIM),
        ranked("B_bias", "k_bias", STATE_DIM),
        ranked("in_proj_mimo_x", "x_proj", HEAD_DIM),
        ranked("in_proj_mimo_z", "z_proj", HEAD_DIM),
        ranked("out_proj_mimo", "out_proj", HEAD_DIM),
        vector("D", "skip", ModelDType::F32, HEADS),
    ];
    let mut plans = Vec::with_capacity(rules.len());
    for (suffix, logical, dtype, checkpoint_shape, operator_shape, transform) in rules {
        let name = format!("model.layers.{layer}.mixer.{suffix}");
        plans.push(checked_weight_plan(
            inventory,
            name,
            format!("layers.{layer}.mamba3.{logical}"),
            dtype,
            checkpoint_shape,
            operator_shape,
            transform,
        )?);
    }
    Ok(plans)
}

pub(crate) fn require_pinned_mini_config(config: &[u8]) -> Result<(), ProductionIngestionError> {
    let digest: String = Sha256::digest(config)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if digest != PINNED_MINI_CONFIG_SHA256 {
        return Err(ProductionIngestionError::UnsupportedFormat {
            reason: "Olala configuration is not the pinned mini profile".into(),
        });
    }
    Ok(())
}

pub(crate) fn checked_weight_plan(
    inventory: &[ModelTensorMetadata],
    name: String,
    logical_name: String,
    dtype: ModelDType,
    checkpoint_shape: Vec<u64>,
    operator_shape: Vec<u64>,
    transform: Transform,
) -> Result<OlalaMambaWeightPlan, ProductionIngestionError> {
    let mut matches = inventory.iter().filter(|tensor| tensor.name == name);
    let tensor = matches
        .next()
        .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
    if matches.next().is_some()
        || tensor.shape != checkpoint_shape
        || tensor.storage_dtype != dtype
        || tensor.quantization.is_some()
        || tensor.layout.is_some()
    {
        return Err(invalid(format!("invalid tensor metadata for {name}")));
    }
    let elements = checkpoint_shape
        .iter()
        .try_fold(1u64, |count, &dim| {
            count
                .checked_mul(dim)
                .filter(|&value| dim > 0 && value <= MAX_ELEMENTS)
        })
        .ok_or_else(|| invalid(format!("invalid tensor shape for {name}")))?;
    let width = if dtype == ModelDType::Bf16 { 2 } else { 4 };
    let length = elements
        .checked_mul(width)
        .ok_or_else(|| invalid("tensor length overflow"))?;
    let offset = tensor
        .offset_bytes
        .ok_or_else(|| invalid(format!("missing tensor offset for {name}")))?;
    if tensor.size_bytes != Some(length) || offset.checked_add(length).is_none() {
        return Err(invalid(format!("invalid tensor range for {name}")));
    }
    Ok(OlalaMambaWeightPlan {
        logical_name,
        checkpoint_shape,
        operator_shape,
        dtype,
        transform,
        range: ProductionPayloadRange {
            identity: name,
            offset,
            length,
            digest: tensor.digest.clone(),
        },
    })
}

pub(crate) fn invalid(reason: impl Into<String>) -> ProductionIngestionError {
    ProductionIngestionError::MalformedMetadata {
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests;
