//! Bounded Mamba-2 tensor adaptation for the pinned Nemotron Nano profile.
//!
//! The caller must authenticate the checkpoint and use the same inspected
//! inventory and payload source. This helper maps only mixer tensors; it is
//! not a complete checkpoint ingestor or a claim of model support.

use crate::nemotron_profile::parse_pinned_nano_config;
use magnetar_runtime::model::{HybridDecoderBlock, ModelDType, ModelTensorMetadata};
use magnetar_runtime::production_model_ingestion::{
    ProductionArtifactPayloadSource, ProductionIngestionError, ProductionPayloadRange,
};
use magnetar_runtime::tensor::HostTensor;

const MAX_ELEMENTS: u64 = 67_108_864;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transform {
    Identity,
    Transpose,
    FlattenConvolution,
}

/// One validated checkpoint tensor and the graph-facing F32 tensor it becomes.
///
/// The plan does not authenticate bytes. It must be used with the payload
/// source from the same authorized inventory. For indexed checkpoints, use
/// authenticated shard discovery with independently trusted shard digests.
#[derive(Clone, Debug)]
pub struct NanoMambaWeightPlan {
    logical_name: String,
    checkpoint_shape: Vec<u64>,
    operator_shape: Vec<u64>,
    dtype: ModelDType,
    transform: Transform,
    range: ProductionPayloadRange,
}

impl NanoMambaWeightPlan {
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

    /// Read one source tensor and decode/reorder it into the graph's F32 layout.
    ///
    /// The source remains responsible for checking its declared and authorized
    /// digests. No checkpoint-wide trust is inferred from this conversion.
    pub fn read_f32<S: ProductionArtifactPayloadSource + ?Sized>(
        &self,
        source: &S,
    ) -> Result<HostTensor, ProductionIngestionError> {
        let width = match self.dtype {
            ModelDType::Bf16 => 2usize,
            ModelDType::F32 => 4usize,
            _ => return Err(invalid("unsupported Mamba-2 storage dtype")),
        };
        let count = self
            .checkpoint_shape
            .iter()
            .try_fold(1u64, |count, &dim| {
                count
                    .checked_mul(dim)
                    .filter(|&value| dim > 0 && value <= MAX_ELEMENTS)
            })
            .ok_or_else(|| invalid("invalid Mamba-2 tensor shape"))?;
        let count = usize::try_from(count).map_err(|_| invalid("Mamba-2 tensor is too large"))?;
        let expected = count
            .checked_mul(width)
            .ok_or_else(|| invalid("Mamba-2 tensor length overflow"))?;
        if u64::try_from(expected).ok() != Some(self.range.length) {
            return Err(invalid("Mamba-2 tensor range has an invalid length"));
        }
        let (rows, cols) = match self.transform {
            Transform::Identity if self.checkpoint_shape == self.operator_shape => (0, 0),
            Transform::FlattenConvolution => match self.checkpoint_shape.as_slice() {
                [channels, 1, kernel] if self.operator_shape == [*channels, *kernel] => (0, 0),
                _ => return Err(invalid("invalid Mamba-2 convolution shape")),
            },
            Transform::Transpose => match self.checkpoint_shape.as_slice() {
                [rows, cols] if self.operator_shape == [*cols, *rows] => (
                    usize::try_from(*rows).map_err(|_| invalid("matrix is too large"))?,
                    usize::try_from(*cols).map_err(|_| invalid("matrix is too large"))?,
                ),
                _ => return Err(invalid("invalid Mamba-2 projection shape")),
            },
            _ => return Err(invalid("invalid Mamba-2 tensor transform")),
        };
        let bytes = source.read_payload(&self.range)?;
        if bytes.len() != expected {
            return Err(invalid("Mamba-2 tensor payload has an invalid length"));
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
                return Err(invalid("Mamba-2 tensor contains a non-finite value"));
            }
            let target = if self.transform == Transform::Transpose {
                (index % cols) * rows + index / cols
            } else {
                index
            };
            values[target] = value;
        }
        HostTensor::new(self.operator_shape.clone(), values)
            .map_err(|error| invalid(format!("invalid Mamba-2 tensor: {error}")))
    }
}

/// Validate the eight mixer tensors for one Mamba layer against the exact
/// pinned configuration and return plans in the Component's input order.
///
/// Other checkpoint tensors are not validated here. The generic Hugging Face
/// ingestor still rejects this hybrid family until its entire mapping and
/// execution path have been qualified.
pub fn plan_pinned_nano_mamba_weights(
    config: &[u8],
    inventory: &[ModelTensorMetadata],
    layer: usize,
) -> Result<Vec<NanoMambaWeightPlan>, ProductionIngestionError> {
    let profile = parse_pinned_nano_config(config)?;
    let architecture = &profile.architecture;
    let hybrid = architecture
        .decoder_extensions
        .mamba2_hybrid
        .as_ref()
        .ok_or_else(|| invalid("pinned Mamba-2 configuration is missing"))?;
    if hybrid.layers.get(layer) != Some(&HybridDecoderBlock::Mamba2) {
        return Err(ProductionIngestionError::UnsupportedFormat {
            reason: format!("layer {layer} is not a pinned Nano Mamba-2 layer"),
        });
    }
    let hidden = architecture.hidden_size;
    let heads = u64::from(hybrid.heads);
    let inner = heads * hybrid.head_dim;
    let channels = inner + 2 * u64::from(hybrid.groups) * hybrid.state_dim;
    let projection = inner + channels + heads;
    let kernel = u64::from(hybrid.conv_kernel);
    let rules = [
        (
            "in_proj.weight",
            "in_proj",
            vec![projection, hidden],
            vec![hidden, projection],
            ModelDType::Bf16,
            Transform::Transpose,
        ),
        (
            "conv1d.weight",
            "conv",
            vec![channels, 1, kernel],
            vec![channels, kernel],
            ModelDType::Bf16,
            Transform::FlattenConvolution,
        ),
        (
            "dt_bias",
            "dt_bias",
            vec![heads],
            vec![heads],
            ModelDType::Bf16,
            Transform::Identity,
        ),
        (
            "A_log",
            "a_log",
            vec![heads],
            vec![heads],
            ModelDType::F32,
            Transform::Identity,
        ),
        (
            "D",
            "d",
            vec![heads],
            vec![heads],
            ModelDType::F32,
            Transform::Identity,
        ),
        (
            "norm.weight",
            "norm",
            vec![inner],
            vec![inner],
            ModelDType::Bf16,
            Transform::Identity,
        ),
        (
            "out_proj.weight",
            "out_proj",
            vec![hidden, inner],
            vec![inner, hidden],
            ModelDType::Bf16,
            Transform::Transpose,
        ),
        (
            "conv1d.bias",
            "conv_bias",
            vec![channels],
            vec![channels],
            ModelDType::Bf16,
            Transform::Identity,
        ),
    ];
    let mut plans = Vec::with_capacity(rules.len());
    for (suffix, logical, checkpoint_shape, operator_shape, dtype, transform) in rules {
        let name = format!("backbone.layers.{layer}.mixer.{suffix}");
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
        let width = match dtype {
            ModelDType::Bf16 => 2,
            ModelDType::F32 => 4,
            _ => unreachable!(),
        };
        let length = elements
            .checked_mul(width)
            .ok_or_else(|| invalid("tensor length overflow"))?;
        let offset = tensor
            .offset_bytes
            .ok_or_else(|| invalid(format!("missing tensor offset for {name}")))?;
        if tensor.size_bytes != Some(length) || offset.checked_add(length).is_none() {
            return Err(invalid(format!("invalid tensor range for {name}")));
        }
        plans.push(NanoMambaWeightPlan {
            logical_name: format!("layers.{layer}.mamba2.{logical}"),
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
        });
    }
    Ok(plans)
}

fn invalid(reason: impl Into<String>) -> ProductionIngestionError {
    ProductionIngestionError::MalformedMetadata {
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests;
