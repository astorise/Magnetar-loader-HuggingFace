use super::*;
use magnetar_runtime::model::ModelDigest;
use std::collections::BTreeSet;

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
fn plans_all_used_non_mixer_tensors_from_the_real_header() {
    let tensors = inventory();
    let mut names = BTreeSet::new();
    let model = plan_pinned_mini_model_weights(CONFIG, &tensors).unwrap();
    assert_eq!(model.len(), 2);
    assert_eq!(model[0].logical_name(), "token_embedding");
    assert_eq!(model[0].operator_shape(), [151_936, 1536]);
    assert_eq!(model[1].logical_name(), "lm_head");
    assert_eq!(model[1].operator_shape(), [1536, 151_936]);
    for plan in &model {
        assert!(names.insert(plan.logical_name().to_owned()));
    }
    for (layer, &kind) in LAYOUT.iter().enumerate() {
        let plans = plan_pinned_mini_block_weights(CONFIG, &tensors, layer).unwrap();
        assert_eq!(plans.len(), if kind == b'V' { 14 } else { 13 });
        for plan in &plans {
            let metadata = tensors
                .iter()
                .find(|tensor| tensor.name == plan.checkpoint_name())
                .unwrap();
            assert_eq!(metadata.shape, plan.checkpoint_shape());
            assert_eq!(metadata.storage_dtype, plan.storage_dtype());
            assert_eq!(metadata.offset_bytes, Some(plan.payload_range().offset));
            assert_eq!(metadata.size_bytes, Some(plan.payload_range().length));
            assert!(names.insert(plan.logical_name().to_owned()));
            assert!(!plan.checkpoint_name().contains("prosres_scalar"));
        }
        let input = plans
            .iter()
            .find(|p| p.logical_name().ends_with("moe.experts_in"))
            .unwrap();
        assert_eq!(input.checkpoint_shape(), [256, 768, 384]);
        assert_eq!(input.operator_shape(), [384, 256 * 768]);
        assert_eq!(
            input.transform(),
            OlalaBlockWeightTransform::PackExpertInput
        );
        let output = plans
            .iter()
            .find(|p| p.logical_name().ends_with("moe.experts_out"))
            .unwrap();
        assert_eq!(output.checkpoint_shape(), [256, 384, 768]);
        assert_eq!(output.operator_shape(), [768, 256 * 384]);
        assert_eq!(
            output.transform(),
            OlalaBlockWeightTransform::PackExpertOutput
        );
    }
    assert_eq!(names.len(), 477);
}

#[test]
fn rejects_unpinned_config_and_inconsistent_metadata() {
    let tensors = inventory();
    let mut changed_config = CONFIG.to_vec();
    changed_config.push(b' ');
    assert!(plan_pinned_mini_model_weights(&changed_config, &tensors).is_err());
    assert!(plan_pinned_mini_block_weights(b"{}", &tensors, 0).is_err());
    assert!(plan_pinned_mini_block_weights(CONFIG, &tensors, 36).is_err());
    let index = tensors
        .iter()
        .position(|t| t.name == "model.layers.0.geodesic_mixer.scale")
        .unwrap();
    let mut changed = tensors.clone();
    changed.remove(index);
    assert!(plan_pinned_mini_block_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed.push(changed[index].clone());
    assert!(plan_pinned_mini_block_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[index].shape = vec![1];
    assert!(plan_pinned_mini_block_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[index].storage_dtype = ModelDType::Bf16;
    assert!(plan_pinned_mini_block_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[index].offset_bytes = Some(u64::MAX);
    assert!(plan_pinned_mini_block_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors.clone();
    changed[index].size_bytes = Some(3);
    assert!(plan_pinned_mini_block_weights(CONFIG, &changed, 0).is_err());
    let mut changed = tensors;
    changed[index].layout = Some("unsupported".into());
    assert!(plan_pinned_mini_block_weights(CONFIG, &changed, 0).is_err());
}

struct Bytes {
    range: ProductionPayloadRange,
    bytes: Vec<u8>,
}
impl ProductionArtifactPayloadSource for Bytes {
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        assert_eq!(range, &self.range);
        Ok(self.bytes.clone())
    }
}

fn plan(
    shape: &[u64],
    output: &[u64],
    dtype: ModelDType,
    transform: OlalaBlockWeightTransform,
) -> OlalaBlockWeightPlan {
    OlalaBlockWeightPlan {
        logical_name: "test".into(),
        checkpoint_shape: shape.to_vec(),
        operator_shape: output.to_vec(),
        dtype,
        transform,
        range: ProductionPayloadRange {
            identity: "source".into(),
            offset: 7,
            length: elements(shape).unwrap() * if dtype == ModelDType::F32 { 4 } else { 2 },
            digest: None,
        },
    }
}

#[test]
fn decodes_scalars_and_packs_matrix_and_expert_axes() {
    let scalar = plan(
        &[],
        &[],
        ModelDType::F32,
        OlalaBlockWeightTransform::Identity,
    );
    let source = Bytes {
        range: scalar.range.clone(),
        bytes: 1.25_f32.to_le_bytes().to_vec(),
    };
    let tensor = scalar.read_f32(&source).unwrap();
    assert!(tensor.shape.is_empty());
    assert_eq!(tensor.data, [1.25]);

    for (shape, output, transform, expected) in [
        (
            vec![2, 3],
            vec![3, 2],
            OlalaBlockWeightTransform::Transpose,
            vec![0., 3., 1., 4., 2., 5.],
        ),
        (
            vec![2, 2, 3],
            vec![3, 4],
            OlalaBlockWeightTransform::PackExpertInput,
            vec![0., 3., 6., 9., 1., 4., 7., 10., 2., 5., 8., 11.],
        ),
        (
            vec![2, 3, 2],
            vec![2, 6],
            OlalaBlockWeightTransform::PackExpertOutput,
            vec![0., 2., 4., 6., 8., 10., 1., 3., 5., 7., 9., 11.],
        ),
    ] {
        let plan = plan(&shape, &output, ModelDType::Bf16, transform);
        let data = (0..elements(&shape).unwrap())
            .flat_map(|i| (((i as f32).to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let source = Bytes {
            range: plan.range.clone(),
            bytes: data,
        };
        let tensor = plan.read_f32(&source).unwrap();
        assert_eq!(tensor.shape, output);
        assert_eq!(tensor.data, expected);
    }
}

#[test]
fn reads_real_geodesic_scalars_and_rejects_bad_payloads() {
    let tensors = inventory();
    let plans = plan_pinned_mini_block_weights(CONFIG, &tensors, 0).unwrap();
    let bytes = include_bytes!("../../testdata/olala-mini/layer0-geodesic.bin");
    assert_eq!(
        ModelDigest::sha256(bytes).value,
        "sha256:b14815a9aad6ed3d1a74a05e4a717eb8a40c9daa24c77078d7f3ec125706d75e"
    );
    for (name, expected) in [
        ("geodesic_mixer.bias", 0.80078125),
        ("geodesic_mixer.scale", 1.546875),
        ("geodesic_mlp.bias", 0.31252673),
        ("geodesic_mlp.scale", 0.36721435),
    ] {
        let plan = plans
            .iter()
            .find(|p| p.logical_name() == format!("layers.0.{name}"))
            .unwrap();
        let start = plan.payload_range().offset as usize;
        let source = Bytes {
            range: plan.range.clone(),
            bytes: bytes[start..start + 4].to_vec(),
        };
        assert_eq!(plan.read_f32(&source).unwrap().data, [expected]);
        let invalid = Bytes {
            range: plan.range.clone(),
            bytes: f32::NAN.to_le_bytes().to_vec(),
        };
        assert!(plan.read_f32(&invalid).is_err());
        let short = Bytes {
            range: plan.range.clone(),
            bytes: vec![0; 3],
        };
        assert!(plan.read_f32(&short).is_err());
    }
}

#[test]
fn loaded_real_geodesic_scalars_match_the_upstream_cpu_reference() {
    let tensors = inventory();
    let plans = plan_pinned_mini_block_weights(CONFIG, &tensors, 0).unwrap();
    let bytes = include_bytes!("../../testdata/olala-mini/layer0-geodesic.bin");
    assert_eq!(
        ModelDigest::sha256(bytes).value,
        "sha256:b14815a9aad6ed3d1a74a05e4a717eb8a40c9daa24c77078d7f3ec125706d75e"
    );
    let scalar = |name: &str| {
        let plan = plans
            .iter()
            .find(|plan| plan.logical_name() == format!("layers.0.{name}"))
            .unwrap();
        let start = plan.payload_range().offset as usize;
        plan.read_f32(&Bytes {
            range: plan.range.clone(),
            bytes: bytes[start..start + 4].to_vec(),
        })
        .unwrap()
    };
    let residual = HostTensor::new([1, 4], vec![1.0, -2.0, 0.5, 4.0]).unwrap();
    let branch = HostTensor::new([1, 4], vec![0.7, 1.2, -1.0, 0.3]).unwrap();
    // Generated independently by the pinned upstream OlalaGeodesicNorm class.
    for (name, expected) in [
        (
            "geodesic_mixer",
            [2.119_403_8, 0.676_431_3, -1.492_441_4, 3.751_424_6],
        ),
        (
            "geodesic_mlp",
            [1.769_033_2, -0.515_297_3, -0.684_998_15, 4.169_624_3],
        ),
    ] {
        let scale = scalar(&format!("{name}.scale"));
        let bias = scalar(&format!("{name}.bias"));
        let output = magnetar_runtime::operator_semantics::geodesic_residual(
            &residual, &branch, &scale, &bias, 0,
        )
        .unwrap();
        for (&actual, &reference) in output.data.iter().zip(&expected) {
            assert!(
                (actual - reference).abs() <= 1e-6,
                "{name}: {actual} != {reference}"
            );
        }
    }
}

#[test]
fn oversized_weights_are_rejected_before_source_read() {
    struct NeverRead;
    impl ProductionArtifactPayloadSource for NeverRead {
        fn read_payload(
            &self,
            _: &ProductionPayloadRange,
        ) -> Result<Vec<u8>, ProductionIngestionError> {
            panic!("oversized payload must not be read")
        }
    }
    let tensors = inventory();
    for plan in plan_pinned_mini_model_weights(CONFIG, &tensors).unwrap() {
        assert!(matches!(
            plan.read_f32(&NeverRead),
            Err(ProductionIngestionError::UnsupportedFormat { .. })
        ));
    }
    for plan in plan_pinned_mini_block_weights(CONFIG, &tensors, 0)
        .unwrap()
        .into_iter()
        .filter(|p| p.logical_name().contains("moe.experts_"))
    {
        assert!(matches!(
            plan.read_f32(&NeverRead),
            Err(ProductionIngestionError::UnsupportedFormat { .. })
        ));
    }
}
