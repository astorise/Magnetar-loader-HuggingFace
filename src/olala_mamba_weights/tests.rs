use super::*;
use magnetar_runtime::model::ModelDigest;
use serde_json::Value;

const CONFIG: &[u8] = include_bytes!("../../tests/fixtures/olala-mini-config.json");

fn inventory() -> Vec<ModelTensorMetadata> {
    let header: Value = serde_json::from_slice(include_bytes!(
        "../../tests/fixtures/olala-mamba3-header.json"
    ))
    .unwrap();
    header
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, tensor)| {
            let shape: Vec<u64> = serde_json::from_value(tensor["shape"].clone()).unwrap();
            let dtype = match tensor["dtype"].as_str().unwrap() {
                "BF16" => ModelDType::Bf16,
                "F32" => ModelDType::F32,
                other => panic!("unexpected fixture dtype {other}"),
            };
            let width = if dtype == ModelDType::Bf16 { 2 } else { 4 };
            ModelTensorMetadata {
                name: name.clone(),
                size_bytes: Some(shape.iter().product::<u64>() * width),
                shape,
                storage_dtype: dtype,
                layout: None,
                shard: None,
                offset_bytes: Some(0),
                quantization: None,
                expected_compute_dtype: None,
                digest: None,
            }
        })
        .collect()
}

#[test]
fn plans_all_pinned_mamba_layers_against_the_checkpoint_header() {
    let tensors = inventory();
    assert_eq!(tensors.len(), 29 * 11);
    // Weight-edge order used by the Olala Component's Mamba graph.
    let graph_weights = [
        "in_proj",
        "in_proj_dyn",
        "dt_bias",
        "b_norm",
        "c_norm",
        "q_bias",
        "k_bias",
        "x_proj",
        "z_proj",
        "out_proj",
        "skip",
    ];
    let mut count = 0;
    for (layer, &kind) in LAYOUT.iter().enumerate() {
        if kind != b'M' {
            assert!(plan_pinned_mini_mamba_weights(CONFIG, &tensors, layer).is_err());
            continue;
        }
        let plans = plan_pinned_mini_mamba_weights(CONFIG, &tensors, layer).unwrap();
        assert_eq!(plans.len(), 11);
        for (plan, graph_weight) in plans.iter().zip(graph_weights) {
            assert_eq!(
                plan.logical_name(),
                format!("layers.{layer}.mamba3.{graph_weight}")
            );
            let actual = tensors
                .iter()
                .find(|tensor| tensor.name == plan.checkpoint_name())
                .unwrap();
            assert_eq!(actual.shape, plan.checkpoint_shape());
            assert_eq!(actual.storage_dtype, plan.storage_dtype());
        }
        count += plans.len();
    }
    assert_eq!(count, tensors.len());
    let first = plan_pinned_mini_mamba_weights(CONFIG, &tensors, 0).unwrap();
    assert_eq!(
        first[0].checkpoint_name(),
        "model.layers.0.mixer.in_proj.weight"
    );
    assert_eq!(first[0].checkpoint_shape(), [6288, 1536]);
    assert_eq!(first[0].operator_shape(), [1536, 6288]);
    assert_eq!(first[5].checkpoint_name(), "model.layers.0.mixer.C_bias");
    assert_eq!(first[5].checkpoint_shape(), [48, 4, 128]);
    assert_eq!(first[5].operator_shape(), [4, 48, 128]);
}

#[test]
fn rejects_unpinned_config_and_inconsistent_inventory() {
    let tensors = inventory();
    assert!(plan_pinned_mini_mamba_weights(b"{}", &tensors, 0).is_err());
    let mut changed_config = CONFIG.to_vec();
    changed_config.push(b' ');
    assert!(plan_pinned_mini_mamba_weights(&changed_config, &tensors, 0).is_err());
    assert!(plan_pinned_mini_mamba_weights(CONFIG, &tensors, 36).is_err());
    let target = tensors
        .iter()
        .position(|tensor| tensor.name == "model.layers.0.mixer.dt_bias")
        .unwrap();
    let mut changed = tensors.clone();
    changed.remove(target);
    assert!(plan_pinned_mini_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed.push(changed[target].clone());
    assert!(plan_pinned_mini_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[target].shape = vec![47];
    assert!(plan_pinned_mini_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[target].storage_dtype = ModelDType::Bf16;
    assert!(plan_pinned_mini_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[target].layout = Some("unsupported-layout".into());
    assert!(plan_pinned_mini_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[target].size_bytes = Some(0);
    assert!(plan_pinned_mini_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[target].offset_bytes = Some(u64::MAX);
    assert!(plan_pinned_mini_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors;
    changed[target].offset_bytes = None;
    assert!(plan_pinned_mini_mamba_weights(CONFIG, &changed, 0).is_err());
}

struct Bytes(Vec<u8>);
impl ProductionArtifactPayloadSource for Bytes {
    fn read_payload(
        &self,
        _range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        Ok(self.0.clone())
    }
}

fn plan(
    shape: &[u64],
    output: &[u64],
    dtype: ModelDType,
    transform: Transform,
) -> OlalaMambaWeightPlan {
    OlalaMambaWeightPlan {
        logical_name: "test".into(),
        checkpoint_shape: shape.to_vec(),
        operator_shape: output.to_vec(),
        dtype,
        transform,
        range: ProductionPayloadRange {
            identity: "test".into(),
            offset: 0,
            length: shape.iter().product::<u64>() * if dtype == ModelDType::Bf16 { 2 } else { 4 },
            digest: None,
        },
    }
}

#[test]
fn decodes_bf16_transposes_and_swaps_head_rank_axes() {
    let bf16 = [1f32, 2., 3., 4., 5., 6.]
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let projection = plan(&[2, 3], &[3, 2], ModelDType::Bf16, Transform::Transpose)
        .read_f32(&Bytes(bf16))
        .unwrap();
    assert_eq!(projection.shape, [3, 2]);
    assert_eq!(projection.data, [1., 4., 2., 5., 3., 6.]);

    let ranked = (0..12)
        .map(|value| value as f32)
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let swapped = plan(
        &[2, 3, 2],
        &[3, 2, 2],
        ModelDType::F32,
        Transform::SwapHeadAndRank,
    )
    .read_f32(&Bytes(ranked))
    .unwrap();
    assert_eq!(swapped.shape, [3, 2, 2]);
    assert_eq!(
        swapped.data,
        [0., 1., 6., 7., 2., 3., 8., 9., 4., 5., 10., 11.]
    );
}

#[test]
fn planned_read_forwards_the_checked_identity_range_and_digest() {
    struct CheckedSource {
        expected: ProductionPayloadRange,
        bytes: Vec<u8>,
    }
    impl ProductionArtifactPayloadSource for CheckedSource {
        fn read_payload(
            &self,
            range: &ProductionPayloadRange,
        ) -> Result<Vec<u8>, ProductionIngestionError> {
            assert_eq!(range, &self.expected);
            Ok(self.bytes.clone())
        }
    }
    let mut tensors = inventory();
    let target = tensors
        .iter_mut()
        .find(|tensor| tensor.name == "model.layers.0.mixer.dt_bias")
        .unwrap();
    let values: Vec<f32> = (0..48).map(|value| value as f32 * 0.25).collect();
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let digest = ModelDigest::sha256(&bytes);
    target.offset_bytes = Some(37);
    target.digest = Some(digest.clone());
    let plans = plan_pinned_mini_mamba_weights(CONFIG, &tensors, 0).unwrap();
    let source = CheckedSource {
        expected: ProductionPayloadRange {
            identity: "model.layers.0.mixer.dt_bias".into(),
            offset: 37,
            length: bytes.len() as u64,
            digest: Some(digest),
        },
        bytes,
    };
    let tensor = plans[2].read_f32(&source).unwrap();
    assert_eq!(tensor.shape, [48]);
    assert_eq!(tensor.data, values);
}

#[test]
fn rejects_invalid_payload_values_lengths_and_transforms() {
    let identity = plan(&[2], &[2], ModelDType::F32, Transform::Identity);
    assert!(identity.read_f32(&Bytes(vec![0; 7])).is_err());
    let nonfinite = [1f32, f32::NAN]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    assert!(identity.read_f32(&Bytes(nonfinite)).is_err());
    let bad_transpose = plan(&[2, 3], &[2, 3], ModelDType::Bf16, Transform::Transpose);
    assert!(bad_transpose.read_f32(&Bytes(vec![0; 12])).is_err());
    let bad_rank = plan(
        &[2, 3, 2],
        &[2, 3, 2],
        ModelDType::F32,
        Transform::SwapHeadAndRank,
    );
    assert!(bad_rank.read_f32(&Bytes(vec![0; 48])).is_err());
    let unsupported = plan(&[1], &[1], ModelDType::F16, Transform::Identity);
    assert!(unsupported.read_f32(&Bytes(vec![0; 4])).is_err());
}
