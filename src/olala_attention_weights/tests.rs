use super::*;
use magnetar_runtime::model::ModelDigest;
use magnetar_runtime::production_model_ingestion::ProductionPayloadRange;

const CONFIG: &[u8] = include_bytes!("../../tests/fixtures/olala-mini-config.json");

fn inventory() -> Vec<ModelTensorMetadata> {
    let header = include_bytes!("../../testdata/olala-mini/model.header");
    assert_eq!(
        ModelDigest::sha256(header).value,
        "sha256:81df2fdc92cc4faa6c66b9786d2103045c6b466a575b31f97151d64f653882f5"
    );
    magnetar_format_safetensors::parse_header(header, 13_579_677_592)
        .unwrap()
        .tensors
}

#[test]
fn plans_every_pinned_attention_layer_against_the_checkpoint_header() {
    let tensors = inventory();
    // Weight-edge order used by the Olala Component's attention graph.
    let graph_weights = [
        "query",
        "a_key",
        "b_key",
        "a_value",
        "b_value",
        "shift_key",
        "shift_value",
        "lambda",
        "q_norm",
        "k_norm",
        "softmax_scaler",
    ];
    let mut count = 0;
    for (layer, &kind) in LAYOUT.iter().enumerate() {
        if kind != b'V' {
            assert!(plan_pinned_mini_attention_weights(CONFIG, &tensors, layer).is_err());
            continue;
        }
        let plans = plan_pinned_mini_attention_weights(CONFIG, &tensors, layer).unwrap();
        assert_eq!(plans.len(), 11);
        for (plan, graph_weight) in plans.iter().zip(graph_weights) {
            assert_eq!(
                plan.logical_name(),
                format!("layers.{layer}.attention.{graph_weight}")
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
    assert_eq!(count, 7 * 11);
    let first = plan_pinned_mini_attention_weights(CONFIG, &tensors, 4).unwrap();
    assert_eq!(
        first[0].checkpoint_name(),
        "model.layers.4.mixer.c_q.weight"
    );
    assert_eq!(first[0].checkpoint_shape(), [6144, 1536]);
    assert_eq!(first[0].operator_shape(), [1536, 6144]);
    assert_eq!(
        first[10].checkpoint_name(),
        "model.layers.4.mixer.softmax_scaler"
    );
    assert_eq!(first[10].storage_dtype(), ModelDType::F32);
}

#[test]
fn rejects_unpinned_config_and_inconsistent_inventory() {
    let tensors = inventory();
    assert!(plan_pinned_mini_attention_weights(b"{}", &tensors, 4).is_err());
    let mut changed_config = CONFIG.to_vec();
    changed_config.push(b' ');
    assert!(plan_pinned_mini_attention_weights(&changed_config, &tensors, 4).is_err());
    assert!(plan_pinned_mini_attention_weights(CONFIG, &tensors, 0).is_err());
    assert!(plan_pinned_mini_attention_weights(CONFIG, &tensors, 36).is_err());
    let target = tensors
        .iter()
        .position(|tensor| tensor.name == "model.layers.4.mixer.softmax_scaler")
        .unwrap();
    let mut changed = tensors.clone();
    changed.remove(target);
    assert!(plan_pinned_mini_attention_weights(CONFIG, &changed, 4).is_err());
    let mut changed = tensors.clone();
    changed.push(changed[target].clone());
    assert!(plan_pinned_mini_attention_weights(CONFIG, &changed, 4).is_err());
    let mut changed = tensors.clone();
    changed[target].shape = vec![47];
    assert!(plan_pinned_mini_attention_weights(CONFIG, &changed, 4).is_err());
    let mut changed = tensors.clone();
    changed[target].storage_dtype = ModelDType::Bf16;
    assert!(plan_pinned_mini_attention_weights(CONFIG, &changed, 4).is_err());
    let mut changed = tensors.clone();
    changed[target].layout = Some("unsupported-layout".into());
    assert!(plan_pinned_mini_attention_weights(CONFIG, &changed, 4).is_err());
    let mut changed = tensors.clone();
    changed[target].size_bytes = Some(0);
    assert!(plan_pinned_mini_attention_weights(CONFIG, &changed, 4).is_err());
    let mut changed = tensors.clone();
    changed[target].offset_bytes = Some(u64::MAX);
    assert!(plan_pinned_mini_attention_weights(CONFIG, &changed, 4).is_err());
    let mut changed = tensors;
    changed[target].offset_bytes = None;
    assert!(plan_pinned_mini_attention_weights(CONFIG, &changed, 4).is_err());
}

#[derive(Clone)]
struct Bytes {
    identity: String,
    digest: Option<ModelDigest>,
    offset: u64,
    length: u64,
    data: Vec<u8>,
}

impl ProductionArtifactPayloadSource for Bytes {
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        assert_eq!(range.identity, self.identity);
        assert_eq!(range.digest, self.digest);
        assert_eq!(range.offset, self.offset);
        assert_eq!(range.length, self.length);
        Ok(self.data.clone())
    }
}

#[test]
fn decodes_and_transposes_attention_tensors_without_losing_source_identity() {
    let mut tensors = inventory();
    let tensor = tensors
        .iter_mut()
        .find(|tensor| tensor.name == "model.layers.4.mixer.W_A_k.weight")
        .unwrap();
    tensor.digest = Some(ModelDigest::sha256(b"test-source"));
    let plan = plan_pinned_mini_attention_weights(CONFIG, &tensors, 4)
        .unwrap()
        .remove(1);
    let data: Vec<_> = (0..48 * 1536)
        .flat_map(|index| {
            let value = (index % 31 + 1) as f32;
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect();
    let metadata = tensors
        .iter()
        .find(|tensor| tensor.name == plan.checkpoint_name())
        .unwrap();
    let source = Bytes {
        identity: plan.checkpoint_name().into(),
        digest: metadata.digest.clone(),
        offset: metadata.offset_bytes.unwrap(),
        length: metadata.size_bytes.unwrap(),
        data,
    };
    let output = plan.read_f32(&source).unwrap();
    assert_eq!(output.shape, [1536, 48]);
    for (row, column) in [(0, 0), (0, 47), (1, 0), (927, 17), (1535, 47)] {
        let checkpoint_index = column * 1536 + row;
        assert_eq!(
            output.data[row * 48 + column],
            (checkpoint_index % 31 + 1) as f32
        );
    }
    let mut invalid = source.data.clone();
    invalid[..2].copy_from_slice(&0x7f80u16.to_le_bytes());
    assert!(
        plan.read_f32(&Bytes {
            data: invalid,
            ..source.clone()
        })
        .is_err()
    );
    let mut short = source.data.clone();
    short.pop();
    assert!(
        plan.read_f32(&Bytes {
            data: short,
            ..source
        })
        .is_err()
    );

    let plan = plan_pinned_mini_attention_weights(CONFIG, &tensors, 4)
        .unwrap()
        .pop()
        .unwrap();
    let metadata = tensors
        .iter()
        .find(|tensor| tensor.name == plan.checkpoint_name())
        .unwrap();
    let values: Vec<f32> = (0..48).map(|value| value as f32 * 0.5).collect();
    let source = Bytes {
        identity: plan.checkpoint_name().into(),
        digest: metadata.digest.clone(),
        offset: metadata.offset_bytes.unwrap(),
        length: metadata.size_bytes.unwrap(),
        data: values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    };
    let output = plan.read_f32(&source).unwrap();
    assert_eq!(output.shape, [48]);
    assert_eq!(output.data, values);
}

/// No checkpoint data is checked in; see the fixture README for generation.
#[test]
#[ignore = "requires pinned Olala attention byte ranges"]
fn real_attention_weights_match_independent_pytorch_conversion() {
    use std::path::Path;

    fn checked(path: &Path, expected: &str) -> Vec<u8> {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(
            ModelDigest::sha256(&bytes).value,
            format!("sha256:{expected}")
        );
        bytes
    }

    struct Regions {
        f32: Vec<u8>,
        bf16: Vec<u8>,
    }
    impl ProductionArtifactPayloadSource for Regions {
        fn read_payload(
            &self,
            range: &ProductionPayloadRange,
        ) -> Result<Vec<u8>, ProductionIngestionError> {
            let (base, bytes) = if range.identity.ends_with("softmax_scaler") {
                (55_829_544, &self.f32)
            } else {
                (11_481_542_688, &self.bf16)
            };
            let start = usize::try_from(range.offset.checked_sub(base).unwrap()).unwrap();
            let length = usize::try_from(range.length).unwrap();
            Ok(bytes[start..start + length].to_vec())
        }
    }

    let root = std::env::var_os("MAGNETAR_OLALA_ATTENTION_DIR")
        .expect("set MAGNETAR_OLALA_ATTENTION_DIR to the reference directory");
    let root = Path::new(&root);
    let header = checked(
        &root.join("olala-header.bin"),
        "81df2fdc92cc4faa6c66b9786d2103045c6b466a575b31f97151d64f653882f5",
    );
    let source = Regions {
        f32: checked(
            &root.join("olala-attention-layer4-f32.bin"),
            "589d98523668c2226beea57b4e69d073b8bd88d686672a32b1798d07c03366eb",
        ),
        bf16: checked(
            &root.join("olala-attention-layer4-bf16.bin"),
            "90c8e3ac8d85c7e17d0bb8370d9d41cd66fa656996ab0322a42b467a8e94d03f",
        ),
    };
    let tensors = magnetar_format_safetensors::parse_header(&header, 13_579_677_592)
        .unwrap()
        .tensors;
    let expected: serde_json::Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/olala-attention-weight-hashes.json"
    ))
    .unwrap();
    let plans = plan_pinned_mini_attention_weights(CONFIG, &tensors, 4).unwrap();
    assert_eq!(expected.as_object().unwrap().len(), plans.len());
    for plan in plans {
        let output = plan.read_f32(&source).unwrap();
        let reference = &expected[plan.checkpoint_name()];
        let shape: Vec<u64> = serde_json::from_value(reference["shape"].clone()).unwrap();
        assert_eq!(output.shape, shape, "{}", plan.checkpoint_name());
        let bytes: Vec<_> = output
            .data
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(
            ModelDigest::sha256(&bytes).value,
            format!("sha256:{}", reference["sha256"].as_str().unwrap()),
            "{}",
            plan.checkpoint_name(),
        );
    }
}
