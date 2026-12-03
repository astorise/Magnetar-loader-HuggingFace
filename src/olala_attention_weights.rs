//! Bounded differential-attention tensor adaptation for the pinned Olala mini.
//!
//! The caller must authenticate the checkpoint and use the same inspected
//! inventory and payload source. This helper maps only attention tensors; it
//! does not enable generic Olala ingestion or qualify full-model inference.

use magnetar_runtime::model::{ModelDType, ModelTensorMetadata};
use magnetar_runtime::production_model_ingestion::{
    ProductionArtifactPayloadSource, ProductionIngestionError,
};
use magnetar_runtime::tensor::HostTensor;

use crate::olala_mamba_weights::{
    LAYOUT, OlalaMambaWeightPlan, Transform, checked_weight_plan, require_pinned_mini_config,
};

const HIDDEN: u64 = 1536;
const QUERY_HEADS: u64 = 48;
const KV_HEADS: u64 = 12;
const HEAD_DIM: u64 = 128;
const RANK: u64 = 4;

/// A checked source tensor and the graph-facing F32 tensor it becomes.
/// The payload source remains responsible for authenticating its bytes.
#[derive(Clone, Debug)]
pub struct OlalaAttentionWeightPlan {
    inner: OlalaMambaWeightPlan,
}

impl OlalaAttentionWeightPlan {
    pub fn checkpoint_name(&self) -> &str {
        self.inner.checkpoint_name()
    }

    pub fn checkpoint_shape(&self) -> &[u64] {
        self.inner.checkpoint_shape()
    }

    pub fn operator_shape(&self) -> &[u64] {
        self.inner.operator_shape()
    }

    pub fn storage_dtype(&self) -> ModelDType {
        self.inner.storage_dtype()
    }

    /// Decode one tensor and convert it to the portable attention's F32
    /// layout, preserving the payload source's trust and range checks.
    pub fn read_f32<S: ProductionArtifactPayloadSource + ?Sized>(
        &self,
        source: &S,
    ) -> Result<HostTensor, ProductionIngestionError> {
        self.inner.read_f32(source)
    }
}

/// Validate the eleven attention tensors for one differential-attention
/// layer of the exact pinned mini configuration, in operator input order.
/// Other tensors are not checked and generic Olala ingestion remains disabled.
pub fn plan_pinned_mini_attention_weights(
    config: &[u8],
    inventory: &[ModelTensorMetadata],
    layer: usize,
) -> Result<Vec<OlalaAttentionWeightPlan>, ProductionIngestionError> {
    require_pinned_mini_config(config)?;
    if LAYOUT.get(layer) != Some(&b'V') {
        return Err(ProductionIngestionError::UnsupportedFormat {
            reason: format!("layer {layer} is not a pinned mini attention layer"),
        });
    }
    let matrix = |name, width| {
        (
            name,
            ModelDType::Bf16,
            vec![width, HIDDEN],
            vec![HIDDEN, width],
            Transform::Transpose,
        )
    };
    let vector = |name, dtype, width| (name, dtype, vec![width], vec![width], Transform::Identity);
    let rules = [
        matrix("c_q.weight", QUERY_HEADS * HEAD_DIM),
        matrix("W_A_k.weight", KV_HEADS * RANK),
        matrix("W_B_k.weight", RANK * HEAD_DIM),
        matrix("W_A_v.weight", KV_HEADS * RANK),
        matrix("W_B_v.weight", RANK * HEAD_DIM),
        matrix("shift_proj_k.weight", KV_HEADS),
        matrix("shift_proj_v.weight", KV_HEADS),
        matrix("lambda_proj.weight", KV_HEADS),
        vector("q_norm.norm.weight", ModelDType::Bf16, HEAD_DIM),
        vector("k_norm.norm.weight", ModelDType::Bf16, HEAD_DIM),
        vector("softmax_scaler", ModelDType::F32, QUERY_HEADS),
    ];
    rules
        .into_iter()
        .map(
            |(suffix, dtype, checkpoint_shape, operator_shape, transform)| {
                let name = format!("model.layers.{layer}.mixer.{suffix}");
                checked_weight_plan(
                    inventory,
                    name,
                    dtype,
                    checkpoint_shape,
                    operator_shape,
                    transform,
                )
                .map(|inner| OlalaAttentionWeightPlan { inner })
            },
        )
        .collect()
}

#[cfg(test)]
mod tests;
