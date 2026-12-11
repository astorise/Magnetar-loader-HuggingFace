//! Non-mixer weight plans for the byte-exact Olala mini checkpoint.
//!
//! Plans validate metadata but do not authenticate a checkpoint. Callers must
//! use an authorized payload source and the same inspected inventory. Large
//! embedding and expert tensors are described but deliberately not fully
//! materialized by this bounded helper.

use crate::olala_mamba_weights::{LAYOUT, invalid, require_pinned_mini_config};
use magnetar_runtime::model::{ModelDType, ModelTensorMetadata};
use magnetar_runtime::production_model_ingestion::{
    MappedPayload, ProductionArtifactPayloadSource, ProductionIngestionError,
    ProductionPayloadRange,
};
use magnetar_runtime::tensor::HostTensor;
use std::sync::Arc;

const MAX_MATERIALIZED_ELEMENTS: u64 = 67_108_864;
const HIDDEN: u64 = 1536;
const VOCABULARY: u64 = 151_936;
const EXPERTS: u64 = 256;
const ROUTED_INPUT: u64 = 384;
const ROUTED_INTERMEDIATE: u64 = 768;
const SHARED_INTERMEDIATE: u64 = 1536;

/// Layout conversion from checkpoint order to the Component's graph order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OlalaBlockWeightTransform {
    Identity,
    Transpose,
    PackExpertInput,
    PackExpertOutput,
}

/// One validated source tensor and its graph-facing identity and shape.
#[derive(Clone, Debug)]
pub struct OlalaBlockWeightPlan {
    logical_name: String,
    checkpoint_shape: Vec<u64>,
    operator_shape: Vec<u64>,
    dtype: ModelDType,
    transform: OlalaBlockWeightTransform,
    range: ProductionPayloadRange,
}

impl OlalaBlockWeightPlan {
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
    pub fn transform(&self) -> OlalaBlockWeightTransform {
        self.transform
    }
    pub fn payload_range(&self) -> &ProductionPayloadRange {
        &self.range
    }

    /// Map the pinned mini's LM head as its stored `[vocabulary, hidden]`
    /// rows. This does not produce the transposed `[hidden, vocabulary]`
    /// graph weight or execute a projection: a consumer must explicitly
    /// support a row-wise projection. An unavailable mapping is an error,
    /// never a request to read the whole tensor.
    ///
    /// As for other mapped payloads, the caller must authorize the source,
    /// and the source must verify declared digests and keep its bytes stable
    /// throughout the mapping's lifetime.
    pub fn map_lm_head_rows<S: ProductionArtifactPayloadSource + ?Sized>(
        &self,
        source: &S,
    ) -> Result<magnetar_runtime::RowTable, ProductionIngestionError> {
        if self.logical_name != "lm_head"
            || self.range.identity != "lm_head.weight"
            || self.dtype != ModelDType::Bf16
            || self.transform != OlalaBlockWeightTransform::Transpose
            || self.checkpoint_shape != [VOCABULARY, HIDDEN]
            || self.operator_shape != [HIDDEN, VOCABULARY]
        {
            return Err(ProductionIngestionError::UnsupportedFormat {
                reason: "Olala tensor is not the pinned mini LM head".into(),
            });
        }
        let mapped = source.map_payload(&self.range)?.ok_or_else(|| {
            ProductionIngestionError::UnsupportedFormat {
                reason: "Olala LM head source cannot map the validated tensor range".into(),
            }
        })?;
        magnetar_runtime::RowTable::new(
            mapped,
            VOCABULARY,
            HIDDEN,
            magnetar_runtime::RowTableDType::Bf16,
        )
        .map_err(|error| invalid(format!("invalid Olala LM head mapping: {error}")))
    }

    /// Decode one tensor to F32. Tensors exceeding the explicit element cap
    /// fail before a source read; they need a separate bounded loading path.
    pub fn read_f32<S: ProductionArtifactPayloadSource + ?Sized>(
        &self,
        source: &S,
    ) -> Result<HostTensor, ProductionIngestionError> {
        let count = elements(&self.checkpoint_shape)?;
        if count > MAX_MATERIALIZED_ELEMENTS {
            return Err(ProductionIngestionError::UnsupportedFormat {
                reason: "Olala block tensor exceeds the bounded F32 materialization limit".into(),
            });
        }
        let count =
            usize::try_from(count).map_err(|_| invalid("Olala block tensor is too large"))?;
        let width = match self.dtype {
            ModelDType::F32 => 4_usize,
            ModelDType::Bf16 => 2_usize,
            _ => return Err(invalid("unsupported Olala block storage dtype")),
        };
        let expected = count
            .checked_mul(width)
            .ok_or_else(|| invalid("Olala block length overflow"))?;
        if u64::try_from(expected).ok() != Some(self.range.length) {
            return Err(invalid("invalid Olala block tensor range"));
        }
        let (rows, cols) = match (self.transform, self.checkpoint_shape.as_slice()) {
            (OlalaBlockWeightTransform::Identity, _)
                if self.checkpoint_shape == self.operator_shape =>
            {
                (0, 0)
            }
            (OlalaBlockWeightTransform::Transpose, [rows, cols])
                if self.operator_shape == [*cols, *rows] =>
            {
                (*rows, *cols)
            }
            (
                OlalaBlockWeightTransform::PackExpertInput
                | OlalaBlockWeightTransform::PackExpertOutput,
                [experts, middle, last],
            ) if experts
                .checked_mul(*middle)
                .is_some_and(|rows| self.operator_shape == [*last, rows]) =>
            {
                (experts * middle, *last)
            }
            _ => return Err(invalid("invalid Olala block tensor transform")),
        };
        let (rows, cols) = (
            usize::try_from(rows).map_err(|_| invalid("Olala block row overflow"))?,
            usize::try_from(cols).map_err(|_| invalid("Olala block column overflow"))?,
        );
        let bytes = source.read_payload(&self.range)?;
        if bytes.len() != expected {
            return Err(invalid("invalid Olala block payload length"));
        }
        let mut values = vec![0.0_f32; count];
        for (index, chunk) in bytes.chunks_exact(width).enumerate() {
            let value = match self.dtype {
                ModelDType::F32 => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                ModelDType::Bf16 => {
                    f32::from_bits(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16)
                }
                _ => unreachable!(),
            };
            if !value.is_finite() {
                return Err(invalid("Olala block tensor contains a non-finite value"));
            }
            let target = if self.transform == OlalaBlockWeightTransform::Identity {
                index
            } else {
                (index % cols) * rows + index / cols
            };
            values[target] = value;
        }
        HostTensor::new(self.operator_shape.clone(), values)
            .map_err(|error| invalid(format!("invalid Olala block tensor: {error}")))
    }

    /// Map a routed-expert tensor once for bounded per-expert reads. A source
    /// that cannot map the range is rejected, with no full-tensor fallback.
    /// The caller must authenticate the source and keep it immutable, as
    /// required by the mapped payload contract.
    pub fn map_experts<S: ProductionArtifactPayloadSource + ?Sized>(
        &self,
        source: &S,
    ) -> Result<OlalaMappedExperts, ProductionIngestionError> {
        let (experts, rows, cols) = match (self.transform, self.checkpoint_shape.as_slice()) {
            (
                OlalaBlockWeightTransform::PackExpertInput
                | OlalaBlockWeightTransform::PackExpertOutput,
                [experts, rows, cols],
            ) if experts
                .checked_mul(*rows)
                .is_some_and(|packed| self.operator_shape == [*cols, packed]) =>
            {
                (*experts, *rows, *cols)
            }
            _ => {
                return Err(ProductionIngestionError::UnsupportedFormat {
                    reason: "Olala tensor is not a packed routed-expert weight".into(),
                });
            }
        };
        if self.dtype != ModelDType::Bf16 {
            return Err(invalid("unsupported Olala expert storage dtype"));
        }
        let count = rows
            .checked_mul(cols)
            .filter(|&count| count > 0 && count <= MAX_MATERIALIZED_ELEMENTS)
            .ok_or_else(|| invalid("invalid Olala expert dimensions"))?;
        let length = count
            .checked_mul(2)
            .ok_or_else(|| invalid("Olala expert byte length overflow"))?;
        if length.checked_mul(experts) != Some(self.range.length) {
            return Err(invalid("invalid Olala expert tensor range"));
        }
        let mapped = source.map_payload(&self.range)?.ok_or_else(|| {
            ProductionIngestionError::UnsupportedFormat {
                reason: "Olala expert source cannot map the validated tensor range".into(),
            }
        })?;
        if mapped.len() != self.range.length {
            return Err(ProductionIngestionError::PayloadOutOfBounds {
                identity: self.range.identity.clone(),
            });
        }
        Ok(OlalaMappedExperts {
            mapped,
            identity: self.range.identity.clone(),
            experts,
            rows,
            cols,
            count: usize::try_from(count).map_err(|_| invalid("Olala expert is too large"))?,
            length: usize::try_from(length).map_err(|_| invalid("Olala expert is too large"))?,
        })
    }
}

/// A mapped expert tensor, reusable across multiple bounded expert reads.
#[derive(Clone, Debug)]
pub struct OlalaMappedExperts {
    mapped: Arc<dyn MappedPayload>,
    identity: String,
    experts: u64,
    rows: u64,
    cols: u64,
    count: usize,
    length: usize,
}

impl OlalaMappedExperts {
    /// Read and transpose one expert into `[input, output]`. This is a
    /// single-expert matrix, not the packed full-graph weight.
    pub fn read_f32(&self, expert: u64) -> Result<HostTensor, ProductionIngestionError> {
        if expert >= self.experts {
            return Err(ProductionIngestionError::PayloadOutOfBounds {
                identity: self.identity.clone(),
            });
        }
        let length =
            u64::try_from(self.length).map_err(|_| invalid("Olala expert is too large"))?;
        let offset = expert
            .checked_mul(length)
            .ok_or_else(|| invalid("Olala expert offset overflow"))?;
        let rows_usize =
            usize::try_from(self.rows).map_err(|_| invalid("Olala expert row overflow"))?;
        let cols_usize =
            usize::try_from(self.cols).map_err(|_| invalid("Olala expert column overflow"))?;
        let mut bytes = vec![0_u8; self.length];
        self.mapped.read_at(offset, &mut bytes)?;
        let mut values = vec![0.0_f32; self.count];
        for (index, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
            let value = f32::from_bits(u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16);
            if !value.is_finite() {
                return Err(invalid("Olala expert tensor contains a non-finite value"));
            }
            values[(index % cols_usize) * rows_usize + index / cols_usize] = value;
        }
        HostTensor::new([self.cols, self.rows], values)
            .map_err(|error| invalid(format!("invalid Olala expert tensor: {error}")))
    }
}

fn elements(shape: &[u64]) -> Result<u64, ProductionIngestionError> {
    shape
        .iter()
        .try_fold(1_u64, |count, &dim| {
            count.checked_mul(dim).filter(|_| dim > 0)
        })
        .ok_or_else(|| invalid("invalid Olala block tensor shape"))
}

struct Rule {
    name: String,
    logical_name: String,
    dtype: ModelDType,
    checkpoint_shape: Vec<u64>,
    operator_shape: Vec<u64>,
    transform: OlalaBlockWeightTransform,
}

fn checked_plan(
    inventory: &[ModelTensorMetadata],
    rule: Rule,
) -> Result<OlalaBlockWeightPlan, ProductionIngestionError> {
    let mut matches = inventory.iter().filter(|tensor| tensor.name == rule.name);
    let tensor = matches
        .next()
        .ok_or_else(|| invalid(format!("missing tensor {}", rule.name)))?;
    if matches.next().is_some()
        || tensor.shape != rule.checkpoint_shape
        || tensor.storage_dtype != rule.dtype
        || tensor.quantization.is_some()
        || tensor.layout.is_some()
    {
        return Err(invalid(format!(
            "invalid tensor metadata for {}",
            rule.name
        )));
    }
    let width = if rule.dtype == ModelDType::F32 { 4 } else { 2 };
    let length = elements(&rule.checkpoint_shape)?
        .checked_mul(width)
        .ok_or_else(|| invalid("Olala block length overflow"))?;
    let offset = tensor
        .offset_bytes
        .ok_or_else(|| invalid(format!("missing tensor offset for {}", rule.name)))?;
    if tensor.size_bytes != Some(length) || offset.checked_add(length).is_none() {
        return Err(invalid(format!("invalid tensor range for {}", rule.name)));
    }
    Ok(OlalaBlockWeightPlan {
        logical_name: rule.logical_name,
        checkpoint_shape: rule.checkpoint_shape,
        operator_shape: rule.operator_shape,
        dtype: rule.dtype,
        transform: rule.transform,
        range: ProductionPayloadRange {
            identity: rule.name,
            offset,
            length,
            digest: tensor.digest.clone(),
        },
    })
}

/// Plan the token embedding and language-model head of the pinned mini.
pub fn plan_pinned_mini_model_weights(
    config: &[u8],
    inventory: &[ModelTensorMetadata],
) -> Result<Vec<OlalaBlockWeightPlan>, ProductionIngestionError> {
    require_pinned_mini_config(config)?;
    [
        Rule {
            name: "model.embedding.weight".into(),
            logical_name: "token_embedding".into(),
            dtype: ModelDType::Bf16,
            checkpoint_shape: vec![VOCABULARY, HIDDEN],
            operator_shape: vec![VOCABULARY, HIDDEN],
            transform: OlalaBlockWeightTransform::Identity,
        },
        Rule {
            name: "lm_head.weight".into(),
            logical_name: "lm_head".into(),
            dtype: ModelDType::Bf16,
            checkpoint_shape: vec![VOCABULARY, HIDDEN],
            operator_shape: vec![HIDDEN, VOCABULARY],
            transform: OlalaBlockWeightTransform::Transpose,
        },
    ]
    .into_iter()
    .map(|rule| checked_plan(inventory, rule))
    .collect()
}

/// Plan non-mixer weights for one pinned mini layer, in Component profile order.
/// The unused `prosres_scalar` buffers are intentionally not mapped.
pub fn plan_pinned_mini_block_weights(
    config: &[u8],
    inventory: &[ModelTensorMetadata],
    layer: usize,
) -> Result<Vec<OlalaBlockWeightPlan>, ProductionIngestionError> {
    require_pinned_mini_config(config)?;
    let kind = *LAYOUT
        .get(layer)
        .ok_or_else(|| ProductionIngestionError::UnsupportedFormat {
            reason: format!("Olala layer {layer} is out of range"),
        })?;
    let prefix = format!("model.layers.{layer}.");
    let logical_prefix = format!("layers.{layer}.");
    let matrix = |name: &str, logical: &str, dtype, output, input| Rule {
        name: format!("{prefix}{name}"),
        logical_name: format!("{logical_prefix}{logical}"),
        dtype,
        checkpoint_shape: vec![output, input],
        operator_shape: vec![input, output],
        transform: OlalaBlockWeightTransform::Transpose,
    };
    let identity = |name: &str, logical: &str, shape: Vec<u64>| Rule {
        name: format!("{prefix}{name}"),
        logical_name: format!("{logical_prefix}{logical}"),
        dtype: ModelDType::F32,
        checkpoint_shape: shape.clone(),
        operator_shape: shape,
        transform: OlalaBlockWeightTransform::Identity,
    };
    let attention = kind == b'V';
    let mixer_width = if attention { 36 * 128 } else { 48 * 64 };
    let mut rules = vec![matrix(
        "mixer_proj.weight",
        "mixer_proj",
        ModelDType::Bf16,
        HIDDEN,
        mixer_width,
    )];
    if attention {
        rules.push(matrix(
            "gate_proj.weight",
            "attention.gate_proj",
            ModelDType::Bf16,
            mixer_width,
            HIDDEN,
        ));
    }
    for branch in ["geodesic_mixer", "geodesic_mlp"] {
        for parameter in ["scale", "bias"] {
            let name = format!("{branch}.{parameter}");
            rules.push(identity(&name, &name, vec![]));
        }
    }
    rules.extend([
        matrix(
            "mlp.moe_gate.weight",
            "moe.router",
            ModelDType::F32,
            EXPERTS,
            HIDDEN,
        ),
        identity("mlp.expert_bias", "moe.selection_bias", vec![EXPERTS]),
        matrix(
            "mlp.down_proj.weight",
            "moe.routed_down",
            ModelDType::Bf16,
            ROUTED_INPUT,
            HIDDEN,
        ),
        matrix(
            "mlp.up_proj.weight",
            "moe.routed_up",
            ModelDType::Bf16,
            HIDDEN,
            ROUTED_INPUT,
        ),
        Rule {
            name: format!("{prefix}mlp.experts.experts.weight"),
            logical_name: format!("{logical_prefix}moe.experts_in"),
            dtype: ModelDType::Bf16,
            checkpoint_shape: vec![EXPERTS, ROUTED_INTERMEDIATE, ROUTED_INPUT],
            operator_shape: vec![ROUTED_INPUT, EXPERTS * ROUTED_INTERMEDIATE],
            transform: OlalaBlockWeightTransform::PackExpertInput,
        },
        Rule {
            name: format!("{prefix}mlp.experts.output_experts.weight"),
            logical_name: format!("{logical_prefix}moe.experts_out"),
            dtype: ModelDType::Bf16,
            checkpoint_shape: vec![EXPERTS, ROUTED_INPUT, ROUTED_INTERMEDIATE],
            operator_shape: vec![ROUTED_INTERMEDIATE, EXPERTS * ROUTED_INPUT],
            transform: OlalaBlockWeightTransform::PackExpertOutput,
        },
        matrix(
            "mlp.shared_experts.fc_1.weight",
            "moe.shared.in",
            ModelDType::Bf16,
            SHARED_INTERMEDIATE,
            HIDDEN,
        ),
        matrix(
            "mlp.shared_experts.fc_2.weight",
            "moe.shared.out",
            ModelDType::Bf16,
            HIDDEN,
            SHARED_INTERMEDIATE,
        ),
    ]);
    rules
        .into_iter()
        .map(|rule| checked_plan(inventory, rule))
        .collect()
}

#[cfg(test)]
mod tests;
