//! Bounded access to the pinned Olala mini embedding and language head.
//!
//! The checkpoint and Component use different names for the same untransposed
//! BF16 table. This adapter forwards the validated checkpoint range to the
//! original source while presenting the Component's name to Model Loading.
//! It refuses whole-table reads if the source cannot map the range.

use crate::olala_block_weights::{OlalaBlockWeightTransform, plan_pinned_mini_model_weights};
use magnetar_runtime::model::ModelTensorMetadata;
use magnetar_runtime::production_model_ingestion::{
    MappedPayload, ProductionArtifactPayloadSource, ProductionIngestionError,
    ProductionPayloadRange,
};
use std::sync::Arc;

/// Prepare the logical metadata and payload adapter for the pinned mini's
/// token table. The input inventory must be the same inspected inventory used
/// by `source`. It is still the caller's responsibility to authorize the
/// artifact and the source and to account for the renamed metadata in its
/// manifest. The source must authenticate declared digests and keep mapped
/// bytes stable for the mapping's lifetime.
///
/// Pass the returned metadata and source to row-addressed materialization,
/// naming `token_embedding` in the row-addressed set. A source that cannot
/// map this table fails rather than falling back to an unbounded read.
pub fn prepare_pinned_mini_embedding_source<S: ProductionArtifactPayloadSource>(
    config: &[u8],
    inventory: &[ModelTensorMetadata],
    source: S,
) -> Result<(ModelTensorMetadata, OlalaEmbeddingPayloadSource<S>), ProductionIngestionError> {
    let plans = plan_pinned_mini_model_weights(config, inventory)?;
    let plan = plans
        .iter()
        .find(|plan| plan.logical_name() == "token_embedding")
        .ok_or_else(|| malformed("missing Olala token embedding plan"))?;
    if plan.transform() != OlalaBlockWeightTransform::Identity
        || plan.checkpoint_shape() != plan.operator_shape()
        || inventory
            .iter()
            .any(|tensor| tensor.name == plan.logical_name())
    {
        return Err(malformed("invalid or conflicting Olala token embedding"));
    }
    let mut metadata = inventory
        .iter()
        .find(|tensor| tensor.name == plan.checkpoint_name())
        .ok_or_else(|| malformed("missing Olala token embedding metadata"))?
        .clone();
    metadata.name = plan.logical_name().to_owned();
    let checkpoint_range = plan.payload_range().clone();
    let mut logical_range = checkpoint_range.clone();
    logical_range.identity = metadata.name.clone();
    Ok((
        metadata,
        OlalaEmbeddingPayloadSource {
            source,
            logical_range,
            checkpoint_range,
        },
    ))
}

/// Prepare the pinned mini's LM-head metadata and source for stored-row
/// materialization. The logical graph shape is `[hidden, vocabulary]`, while
/// the BF16 checkpoint bytes are `[vocabulary, hidden]`; the metadata marks
/// the stored bytes as transposed. Consumers must explicitly support this
/// orientation; this adapter does not implement a projection or enable
/// production graph execution.
///
/// The caller must authorize the artifact and source, use the same inspected
/// inventory and account for the renamed metadata in its manifest. The source
/// must authenticate declared digests and keep mapped bytes stable. Pass
/// `lm_head` in the row-addressed set; whole-tensor fallback is refused.
pub fn prepare_pinned_mini_lm_head_source<S: ProductionArtifactPayloadSource>(
    config: &[u8],
    inventory: &[ModelTensorMetadata],
    source: S,
) -> Result<(ModelTensorMetadata, OlalaLmHeadPayloadSource<S>), ProductionIngestionError> {
    let plans = plan_pinned_mini_model_weights(config, inventory)?;
    let plan = plans
        .iter()
        .find(|plan| plan.logical_name() == "lm_head")
        .ok_or_else(|| malformed("missing Olala LM head plan"))?;
    if plan.transform() != OlalaBlockWeightTransform::Transpose
        || inventory
            .iter()
            .any(|tensor| tensor.name == plan.logical_name())
    {
        return Err(malformed("invalid or conflicting Olala LM head"));
    }
    let mut metadata = inventory
        .iter()
        .find(|tensor| tensor.name == plan.checkpoint_name())
        .ok_or_else(|| malformed("missing Olala LM head metadata"))?
        .clone();
    metadata.name = plan.logical_name().to_owned();
    metadata.shape = plan.operator_shape().to_vec();
    metadata.layout = Some(magnetar_runtime::packed_weight::TRANSPOSED_STORAGE_LAYOUT.into());
    let checkpoint_range = plan.payload_range().clone();
    let mut logical_range = checkpoint_range.clone();
    logical_range.identity = metadata.name.clone();
    Ok((
        metadata,
        OlalaEmbeddingPayloadSource {
            source,
            logical_range,
            checkpoint_range,
        },
    ))
}

fn malformed(reason: &str) -> ProductionIngestionError {
    ProductionIngestionError::MalformedMetadata {
        reason: reason.into(),
    }
}

/// A payload source that maps an Olala table under its graph name.
/// Other tensor identities pass through unchanged.
pub struct OlalaEmbeddingPayloadSource<S> {
    source: S,
    logical_range: ProductionPayloadRange,
    checkpoint_range: ProductionPayloadRange,
}

/// The same bounded forwarding adapter when used for the pinned LM head.
pub type OlalaLmHeadPayloadSource<S> = OlalaEmbeddingPayloadSource<S>;

impl<S: ProductionArtifactPayloadSource> ProductionArtifactPayloadSource
    for OlalaEmbeddingPayloadSource<S>
{
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        if range.identity != self.logical_range.identity {
            return self.source.read_payload(range);
        }
        self.check_range(range)?;
        Err(ProductionIngestionError::UnsupportedFormat {
            reason: "Olala table requires a mapped source; whole-table reads are disabled".into(),
        })
    }

    fn map_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Option<Arc<dyn MappedPayload>>, ProductionIngestionError> {
        if range.identity != self.logical_range.identity {
            return self.source.map_payload(range);
        }
        self.check_range(range)?;
        let mapping = self.source.map_payload(&self.checkpoint_range)?;
        if mapping
            .as_ref()
            .is_some_and(|mapping| mapping.len() != range.length)
        {
            return Err(ProductionIngestionError::PayloadOutOfBounds {
                identity: range.identity.clone(),
            });
        }
        Ok(mapping)
    }
}

impl<S> OlalaEmbeddingPayloadSource<S> {
    fn check_range(&self, range: &ProductionPayloadRange) -> Result<(), ProductionIngestionError> {
        if range != &self.logical_range {
            return Err(ProductionIngestionError::PayloadOutOfBounds {
                identity: range.identity.clone(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
