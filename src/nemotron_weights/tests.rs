use super::*;
use serde_json::Value;

const CONFIG: &[u8] = include_bytes!("../../tests/fixtures/nemotron-nano-config.json");

fn inventory() -> Vec<ModelTensorMetadata> {
    let header: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/nano-mamba2-headers.json"
    ))
    .unwrap();
    header["tensors"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, tensor)| {
            let shape: Vec<u64> = tensor["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap())
                .collect();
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
fn plans_every_pinned_mamba_layer_from_the_real_header_inventory() {
    let tensors = inventory();
    assert_eq!(tensors.len(), 184);
    let profile = parse_pinned_nano_config(CONFIG).unwrap();
    let layers = &profile
        .architecture
        .decoder_extensions
        .mamba2_hybrid
        .unwrap()
        .layers;
    let mut count = 0;
    for (layer, kind) in layers.iter().enumerate() {
        if *kind != HybridDecoderBlock::Mamba2 {
            assert!(plan_pinned_nano_mamba_weights(CONFIG, &tensors, layer).is_err());
            continue;
        }
        let plans = plan_pinned_nano_mamba_weights(CONFIG, &tensors, layer).unwrap();
        assert_eq!(plans.len(), 8);
        for plan in &plans {
            let actual = tensors
                .iter()
                .find(|tensor| tensor.name == plan.checkpoint_name())
                .unwrap();
            assert_eq!(actual.shape, plan.checkpoint_shape());
            assert_eq!(actual.storage_dtype, plan.storage_dtype());
            assert!(
                plan.logical_name()
                    .starts_with(&format!("layers.{layer}.mamba2."))
            );
        }
        count += plans.len();
    }
    assert_eq!(count, tensors.len());
    let plans = plan_pinned_nano_mamba_weights(CONFIG, &tensors, 0).unwrap();
    let names: Vec<_> = plans
        .iter()
        .map(NanoMambaWeightPlan::logical_name)
        .collect();
    assert_eq!(
        names,
        [
            "layers.0.mamba2.in_proj",
            "layers.0.mamba2.conv",
            "layers.0.mamba2.dt_bias",
            "layers.0.mamba2.a_log",
            "layers.0.mamba2.d",
            "layers.0.mamba2.norm",
            "layers.0.mamba2.out_proj",
            "layers.0.mamba2.conv_bias",
        ]
    );
    assert_eq!(plans[0].logical_name(), "layers.0.mamba2.in_proj");
    assert_eq!(plans[0].checkpoint_shape(), [10304, 2688]);
    assert_eq!(plans[0].operator_shape(), [2688, 10304]);
    assert_eq!(plans[1].logical_name(), "layers.0.mamba2.conv");
    assert_eq!(plans[1].checkpoint_shape(), [6144, 1, 4]);
    assert_eq!(plans[1].operator_shape(), [6144, 4]);
    assert_eq!(plans[3].logical_name(), "layers.0.mamba2.a_log");
    assert_eq!(plans[4].logical_name(), "layers.0.mamba2.d");
    assert_eq!(plans[6].operator_shape(), [4096, 2688]);
    assert_eq!(plans[7].logical_name(), "layers.0.mamba2.conv_bias");
}

#[test]
fn rejects_unpinned_config_and_inconsistent_tensor_inventory() {
    let tensors = inventory();
    assert!(plan_pinned_nano_mamba_weights(b"{}", &tensors, 0).is_err());
    assert!(plan_pinned_nano_mamba_weights(CONFIG, &tensors, 52).is_err());
    let target = tensors
        .iter()
        .position(|tensor| tensor.name == "backbone.layers.0.mixer.A_log")
        .unwrap();

    let mut changed = tensors.clone();
    changed.remove(target);
    assert!(plan_pinned_nano_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed.push(changed[target].clone());
    assert!(plan_pinned_nano_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[target].shape = vec![63];
    assert!(plan_pinned_nano_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[target].storage_dtype = ModelDType::Bf16;
    assert!(plan_pinned_nano_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[target].size_bytes = Some(0);
    assert!(plan_pinned_nano_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[target].offset_bytes = Some(u64::MAX);
    assert!(plan_pinned_nano_mamba_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors;
    changed[target].offset_bytes = None;
    assert!(plan_pinned_nano_mamba_weights(CONFIG, &changed, 0).is_err());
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
) -> NanoMambaWeightPlan {
    NanoMambaWeightPlan {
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
fn reads_bf16_transposes_and_flattens_depthwise_convolutions() {
    let bf16 = [1f32, 2., 3., 4., 5., 6.]
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let projection = plan(&[2, 3], &[3, 2], ModelDType::Bf16, Transform::Transpose)
        .read_f32(&Bytes(bf16))
        .unwrap();
    assert_eq!(projection.shape, [3, 2]);
    assert_eq!(projection.data, [1., 4., 2., 5., 3., 6.]);

    let f32_bytes = [1f32, 2., 3., 4.]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let convolution = plan(
        &[2, 1, 2],
        &[2, 2],
        ModelDType::F32,
        Transform::FlattenConvolution,
    )
    .read_f32(&Bytes(f32_bytes))
    .unwrap();
    assert_eq!(convolution.shape, [2, 2]);
    assert_eq!(convolution.data, [1., 2., 3., 4.]);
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
    let bad_convolution = plan(
        &[2, 2, 2],
        &[2, 4],
        ModelDType::Bf16,
        Transform::FlattenConvolution,
    );
    assert!(bad_convolution.read_f32(&Bytes(vec![0; 16])).is_err());
}
