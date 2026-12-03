//! Strict graph configuration mapping for the pinned Olala mini checkpoint.
//!
//! This describes one checkpoint; it does not ingest its weights or enable
//! the generic hybrid ingestor. The caller must still authenticate the model.

use crate::olala_mamba_weights::require_pinned_mini_config;
use magnetar_runtime::model::{
    DecoderExtensions, DifferentialGateActivation, DifferentialOutputGate, DifferentialTpaConfig,
    ExpertNormalization, ExpertRoutingConfig, ExpertScoring, GeodesicHybridConfig,
    GeodesicHybridMixer, Mamba3MixerConfig, MixtureOfExpertsConfig, ModelArchitectureConfig,
};
use magnetar_runtime::production_model_ingestion::ProductionIngestionError;
use serde::Deserialize;

/// Graph configuration and context limit for the pinned Olala mini artifact.
#[derive(Clone, Debug, PartialEq)]
pub struct OlalaMiniProfile {
    pub architecture: ModelArchitectureConfig,
    pub max_positions: u64,
}

#[derive(Deserialize)]
struct SourceConfig {
    model_type: String,
    layers_config: String,
    hidden_size: u64,
    intermediate_size: u64,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_signal_heads_diff: u32,
    head_dim: u64,
    tpa_rank: u32,
    vocab_size: u64,
    max_position_embeddings: u64,
    norm_epsilon: f64,
    zero_centered_gamma: bool,
    rope_theta: f64,
    tie_word_embeddings: bool,
    bos_token_id: u32,
    eos_token_id: u32,
    expand_factor: u64,
    mamba_headdim: u64,
    mamba_ngroups: u32,
    mamba_mimo_dim: u32,
    mamba_d_state: u64,
    slw_wsize: u64,
    softcap_attn: f64,
    use_completed_p: bool,
    moe_num_routed_experts: u32,
    moe_num_active_experts: u32,
    moe_routed_input_dim: u64,
    moe_routed_intermediate_size: u64,
    moe_shared_intermediate_size: u64,
    moe_routed_scaling_factor: f64,
}

/// Map the byte-exact published configuration to the experimental portable
/// graph contract. Other variants remain unsupported even if their model type
/// is Olala. The fixed attention-gate offset, attention BF16 rounding,
/// embedding normalization epsilon and Mamba decay floor follow the pinned
/// upstream implementation and the Component's reference profiles.
pub fn parse_pinned_mini_config(
    bytes: &[u8],
) -> Result<OlalaMiniProfile, ProductionIngestionError> {
    require_pinned_mini_config(bytes)?;
    let invalid = |reason: String| ProductionIngestionError::MalformedMetadata { reason };
    let raw: SourceConfig = serde_json::from_slice(bytes)
        .map_err(|error| invalid(format!("invalid pinned Olala configuration: {error}")))?;
    if raw.model_type != "olala" {
        return Err(invalid(
            "pinned configuration has an unexpected model type".into(),
        ));
    }
    let layers: Vec<_> = raw
        .layers_config
        .bytes()
        .map(|kind| match kind {
            b'M' => Ok(GeodesicHybridMixer::Mamba3),
            b'V' => Ok(GeodesicHybridMixer::DifferentialTpa),
            _ => Err(invalid("unsupported pinned Olala mixer".into())),
        })
        .collect::<Result<_, _>>()?;
    let kv_heads = raw
        .num_attention_heads
        .checked_sub(raw.num_signal_heads_diff)
        .filter(|&value| value > 0)
        .ok_or_else(|| invalid("invalid differential attention head counts".into()))?;
    let inner = raw
        .hidden_size
        .checked_mul(raw.expand_factor)
        .ok_or_else(|| invalid("Mamba inner dimension overflow".into()))?;
    if raw.mamba_headdim == 0 || !inner.is_multiple_of(raw.mamba_headdim) || raw.head_dim == 0 {
        return Err(invalid("invalid pinned mixer geometry".into()));
    }
    let mamba_heads = u32::try_from(inner / raw.mamba_headdim)
        .map_err(|_| invalid("Mamba head count overflow".into()))?;
    let architecture = ModelArchitectureConfig {
        hidden_size: raw.hidden_size,
        intermediate_size: raw.intermediate_size,
        num_hidden_layers: raw.num_hidden_layers,
        num_attention_heads: raw.num_attention_heads,
        num_key_value_heads: kv_heads,
        head_dim: raw.head_dim,
        vocab_size: raw.vocab_size,
        rms_norm_eps: raw.norm_epsilon as f32,
        rope_theta: raw.rope_theta,
        rope_layers: Some(vec![false; layers.len()]),
        hidden_activation: Some("relu_squared".into()),
        tie_word_embeddings: raw.tie_word_embeddings,
        attention_bias: false,
        mixture_of_experts: Some(MixtureOfExpertsConfig {
            experts: raw.moe_num_routed_experts,
            experts_per_token: raw.moe_num_active_experts,
            expert_intermediate_size: raw.moe_routed_intermediate_size,
            shared_expert_intermediate_size: Some(raw.moe_shared_intermediate_size),
            normalize_top_k: true,
        }),
        moe_layers: Some(vec![true; layers.len()]),
        expert_routing: Some(ExpertRoutingConfig {
            scoring: ExpertScoring::Sigmoid,
            groups: None,
            routed_scaling_factor: raw.moe_routed_scaling_factor,
            selection_bias: true,
            normalization: Some(ExpertNormalization::MultipleExperts),
            shared_expert_gated: false,
        }),
        decoder_extensions: DecoderExtensions {
            geodesic_hybrid: Some(GeodesicHybridConfig {
                layers,
                mamba3: Mamba3MixerConfig {
                    heads: mamba_heads,
                    head_dim: raw.mamba_headdim,
                    groups: raw.mamba_ngroups,
                    rank: raw.mamba_mimo_dim,
                    state_dim: raw.mamba_d_state,
                    angles: raw.mamba_d_state / 4,
                    epsilon: raw.norm_epsilon,
                    decay_floor: 1e-4,
                    zero_centered_norm: raw.zero_centered_gamma,
                },
                attention: DifferentialTpaConfig {
                    query_heads: raw.num_attention_heads,
                    signal_heads: raw.num_signal_heads_diff,
                    kv_heads,
                    head_dim: raw.head_dim,
                    rank: raw.tpa_rank,
                    epsilon: raw.norm_epsilon,
                    zero_centered_norm: raw.zero_centered_gamma,
                    score_scale: if raw.use_completed_p {
                        1.0 / raw.head_dim as f64
                    } else {
                        1.0 / (raw.head_dim as f64).sqrt()
                    },
                    softcap: raw.softcap_attn,
                    window_left: raw.slw_wsize,
                    round_bfloat16: true,
                },
                attention_gate: Some(DifferentialOutputGate {
                    activation: DifferentialGateActivation::Silu,
                    offset: 1.15,
                }),
                routed_input_size: raw.moe_routed_input_dim,
                embedding_l2_epsilon: 1e-12,
                max_positions: raw.max_position_embeddings,
            }),
            ..Default::default()
        },
        bos_token_id: Some(raw.bos_token_id),
        eos_token_id: Some(raw.eos_token_id),
        ..Default::default()
    };
    architecture
        .validate()
        .map_err(|error| invalid(format!("inconsistent pinned Olala profile: {error}")))?;
    Ok(OlalaMiniProfile {
        architecture,
        max_positions: raw.max_position_embeddings,
    })
}

#[cfg(test)]
mod tests;
