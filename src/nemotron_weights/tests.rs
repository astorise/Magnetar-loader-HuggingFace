use super::*;
use serde_json::Value;
use std::collections::BTreeMap;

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

fn encode_bf16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn encode_f32(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A tiny stand-in for an authenticated Safetensors payload source. It checks
/// the requested range against the planned identity, offset, length and digest
/// before returning only the bytes for that tensor. The simulated file length
/// bounds offsets without allocating the checkpoint's much larger payload.
struct AuthorizedRanges {
    file_length: u64,
    ranges: BTreeMap<String, (ProductionPayloadRange, Vec<u8>)>,
}

impl AuthorizedRanges {
    fn new(
        file_length: u64,
        inventory: &[ModelTensorMetadata],
        payloads: BTreeMap<String, Vec<u8>>,
    ) -> Self {
        let ranges = inventory
            .iter()
            .filter_map(|tensor| {
                payloads.get(&tensor.name).map(|payload| {
                    (
                        tensor.name.clone(),
                        (
                            ProductionPayloadRange {
                                identity: tensor.name.clone(),
                                offset: tensor.offset_bytes.unwrap(),
                                length: tensor.size_bytes.unwrap(),
                                digest: tensor.digest.clone(),
                            },
                            payload.clone(),
                        ),
                    )
                })
            })
            .collect();
        Self {
            file_length,
            ranges,
        }
    }
}

impl ProductionArtifactPayloadSource for AuthorizedRanges {
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        let end = range
            .offset
            .checked_add(range.length)
            .filter(|&end| end <= self.file_length)
            .ok_or_else(|| ProductionIngestionError::PayloadOutOfBounds {
                identity: range.identity.clone(),
            })?;
        let _ = end;
        let (authorized, payload) = self.ranges.get(&range.identity).ok_or_else(|| {
            ProductionIngestionError::PayloadUnavailable {
                identity: range.identity.clone(),
            }
        })?;
        if authorized != range || payload.len() as u64 != range.length {
            return Err(ProductionIngestionError::PayloadUnavailable {
                identity: range.identity.clone(),
            });
        }
        if let Some(expected) = &range.digest
            && magnetar_runtime::model::ModelDigest::sha256(payload) != *expected
        {
            return Err(ProductionIngestionError::IntegrityMismatch {
                identity: range.identity.clone(),
            });
        }
        Ok(payload.clone())
    }
}

fn layer_zero_inventory_with_offsets() -> (Vec<ModelTensorMetadata>, u64) {
    let mut tensors = inventory();
    let mut next_offset = 16u64;
    for tensor in tensors
        .iter_mut()
        .filter(|tensor| tensor.name.starts_with("backbone.layers.0.mixer."))
    {
        tensor.offset_bytes = Some(next_offset);
        next_offset += tensor.size_bytes.unwrap();
    }
    (tensors, next_offset)
}

#[test]
fn pinned_mamba_plan_reads_authenticated_ranges_and_decodes_checkpoint_dtypes() {
    let (mut tensors, file_length) = layer_zero_inventory_with_offsets();
    let dt_bias_name = "backbone.layers.0.mixer.dt_bias";
    let a_log_name = "backbone.layers.0.mixer.A_log";
    let dt_bias_values: Vec<_> = (0..64).map(|index| (index as f32 - 24.0) / 8.0).collect();
    let a_log_values: Vec<_> = (0..64).map(|index| -0.5 - index as f32 / 64.0).collect();
    let mut payloads = BTreeMap::from([
        (dt_bias_name.to_string(), encode_bf16(&dt_bias_values)),
        (a_log_name.to_string(), encode_f32(&a_log_values)),
    ]);
    for name in [dt_bias_name, a_log_name] {
        let metadata = tensors
            .iter_mut()
            .find(|tensor| tensor.name == name)
            .unwrap();
        metadata.digest = Some(magnetar_runtime::model::ModelDigest::sha256(
            &payloads[name],
        ));
    }

    let plans = plan_pinned_nano_mamba_weights(CONFIG, &tensors, 0).unwrap();
    assert_eq!(plans.len(), 8);
    let mut spans: Vec<_> = plans
        .iter()
        .map(|plan| {
            (
                plan.range.offset,
                plan.range.offset + plan.range.length,
                plan.checkpoint_name(),
            )
        })
        .collect();
    spans.sort_by_key(|span| span.0);
    assert!(spans.iter().all(|span| span.1 <= file_length));
    for adjacent in spans.windows(2) {
        assert!(
            adjacent[0].1 <= adjacent[1].0,
            "{} overlaps {}",
            adjacent[0].2,
            adjacent[1].2
        );
    }

    let source = AuthorizedRanges::new(file_length, &tensors, payloads.clone());
    let dt_bias = plans
        .iter()
        .find(|plan| plan.checkpoint_name() == dt_bias_name)
        .unwrap()
        .read_f32(&source)
        .unwrap();
    assert_eq!(dt_bias.shape, [64]);
    assert_eq!(dt_bias.data, dt_bias_values);

    let a_log = plans
        .iter()
        .find(|plan| plan.checkpoint_name() == a_log_name)
        .unwrap()
        .read_f32(&source)
        .unwrap();
    assert_eq!(a_log.shape, [64]);
    assert_eq!(a_log.data, a_log_values);

    let mut corrupted_payloads = payloads;
    corrupted_payloads
        .get_mut(dt_bias_name)
        .unwrap()
        .iter_mut()
        .for_each(|byte| *byte ^= 1);
    let corrupted_source = AuthorizedRanges::new(file_length, &tensors, corrupted_payloads);
    let dt_bias_plan = plans
        .iter()
        .find(|plan| plan.checkpoint_name() == dt_bias_name)
        .unwrap();
    assert_eq!(
        dt_bias_plan.read_f32(&corrupted_source),
        Err(ProductionIngestionError::IntegrityMismatch {
            identity: dt_bias_name.into()
        })
    );
}

#[test]
fn pinned_mamba_plan_rejects_payload_ranges_past_the_shard_end() {
    let (mut tensors, file_length) = layer_zero_inventory_with_offsets();
    let a_log_name = "backbone.layers.0.mixer.A_log";
    let metadata = tensors
        .iter_mut()
        .find(|tensor| tensor.name == a_log_name)
        .unwrap();
    metadata.offset_bytes = Some(file_length);
    let plan = plan_pinned_nano_mamba_weights(CONFIG, &tensors, 0)
        .unwrap()
        .into_iter()
        .find(|plan| plan.checkpoint_name() == a_log_name)
        .unwrap();
    let values: Vec<_> = (0..64).map(|index| index as f32).collect();
    let bytes = encode_f32(&values);
    let mut payloads = BTreeMap::new();
    payloads.insert(a_log_name.to_string(), bytes.clone());
    let source = AuthorizedRanges::new(file_length, &tensors, payloads);

    assert_eq!(
        plan.read_f32(&source),
        Err(ProductionIngestionError::PayloadOutOfBounds {
            identity: a_log_name.into()
        })
    );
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
