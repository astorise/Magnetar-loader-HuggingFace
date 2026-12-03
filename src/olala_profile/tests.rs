use super::*;

const CONFIG: &[u8] = include_bytes!("../../tests/fixtures/olala-mini-config.json");

#[test]
fn pinned_mini_profile_keeps_layer_order_geometry_and_numerics() {
    let profile = parse_pinned_mini_config(CONFIG).unwrap();
    let architecture = &profile.architecture;
    assert_eq!(profile.max_positions, 100_000);
    assert_eq!(
        (architecture.hidden_size, architecture.num_hidden_layers),
        (1536, 36)
    );
    assert_eq!(
        (
            architecture.num_attention_heads,
            architecture.num_key_value_heads,
            architecture.head_dim
        ),
        (48, 12, 128)
    );
    assert_eq!(
        (architecture.bos_token_id, architecture.eos_token_id),
        (Some(151_643), Some(151_645))
    );
    assert_eq!(architecture.rope_layers, Some(vec![false; 36]));
    assert_eq!(architecture.moe_layers, Some(vec![true; 36]));
    let hybrid = architecture
        .decoder_extensions
        .geodesic_hybrid
        .as_ref()
        .unwrap();
    let pattern: String = hybrid
        .layers
        .iter()
        .map(|kind| match kind {
            GeodesicHybridMixer::Mamba3 => 'M',
            GeodesicHybridMixer::DifferentialTpa => 'V',
        })
        .collect();
    assert_eq!(pattern, "MMMMVMMMMVMMMMVMMMMVMMMMVMMMMVMMMMVM");
    let mamba = hybrid.mamba3;
    assert_eq!(
        (
            mamba.heads,
            mamba.head_dim,
            mamba.groups,
            mamba.rank,
            mamba.state_dim,
            mamba.angles
        ),
        (48, 64, 1, 4, 128, 32)
    );
    assert_eq!(
        (mamba.epsilon, mamba.decay_floor, mamba.zero_centered_norm),
        (1e-6, 1e-4, true)
    );
    let attention = hybrid.attention;
    assert_eq!(
        (
            attention.query_heads,
            attention.signal_heads,
            attention.kv_heads,
            attention.head_dim,
            attention.rank
        ),
        (48, 36, 12, 128, 4)
    );
    assert_eq!(
        (
            attention.score_scale,
            attention.softcap,
            attention.window_left,
            attention.round_bfloat16
        ),
        (1.0 / 128.0, 150.0, 32_768, true)
    );
    assert_eq!(attention.epsilon, 1e-6);
    assert!(attention.zero_centered_norm);
    assert_eq!(
        hybrid.attention_gate,
        Some(DifferentialOutputGate {
            activation: DifferentialGateActivation::Silu,
            offset: 1.15
        })
    );
    assert_eq!(
        (hybrid.routed_input_size, hybrid.embedding_l2_epsilon),
        (384, 1e-12)
    );
    let moe = architecture.mixture_of_experts.unwrap();
    assert_eq!(
        (
            moe.experts,
            moe.experts_per_token,
            moe.expert_intermediate_size,
            moe.shared_expert_intermediate_size
        ),
        (256, 6, 768, Some(1536))
    );
    let routing = architecture.expert_routing.unwrap();
    assert_eq!(routing.scoring, ExpertScoring::Sigmoid);
    assert_eq!(
        routing.normalization,
        Some(ExpertNormalization::MultipleExperts)
    );
    assert_eq!(routing.routed_scaling_factor, 2.45);
    assert!(routing.selection_bias && !routing.shared_expert_gated);
}

#[test]
fn any_unpinned_configuration_is_rejected() {
    let mut changed = CONFIG.to_vec();
    changed.push(b' ');
    assert!(matches!(
        parse_pinned_mini_config(&changed),
        Err(ProductionIngestionError::UnsupportedFormat { .. })
    ));
    assert!(matches!(
        parse_pinned_mini_config(b"{}"),
        Err(ProductionIngestionError::UnsupportedFormat { .. })
    ));
}
