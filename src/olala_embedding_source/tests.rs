use super::*;
use magnetar_runtime::model::ModelDigest;
use magnetar_runtime::{RowTable, RowTableDType};
use std::sync::Mutex;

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

#[derive(Debug)]
struct SparseRows {
    length: u64,
    reads: Arc<Mutex<Vec<(u64, usize)>>>,
}

impl MappedPayload for SparseRows {
    fn len(&self) -> u64 {
        self.length
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), ProductionIngestionError> {
        let length = u64::try_from(out.len()).unwrap();
        if offset
            .checked_add(length)
            .is_none_or(|end| end > self.length)
            || !offset.is_multiple_of(1536 * 2)
            || out.len() != 1536 * 2
        {
            return Err(ProductionIngestionError::PayloadOutOfBounds {
                identity: "sparse".into(),
            });
        }
        self.reads.lock().unwrap().push((offset, out.len()));
        let value = (offset / (1536 * 2) + 1) as f32;
        let bf16 = ((value.to_bits() >> 16) as u16).to_le_bytes();
        for chunk in out.as_chunks_mut::<2>().0 {
            chunk.copy_from_slice(&bf16);
        }
        Ok(())
    }

    fn prefetch(&self, _spans: &[(u64, u64)]) {}
}

struct RecordingSource {
    mapping: Option<Arc<SparseRows>>,
    maps: Arc<Mutex<Vec<ProductionPayloadRange>>>,
    reads: Arc<Mutex<Vec<ProductionPayloadRange>>>,
}

impl ProductionArtifactPayloadSource for RecordingSource {
    fn read_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Vec<u8>, ProductionIngestionError> {
        self.reads.lock().unwrap().push(range.clone());
        Ok(vec![7])
    }

    fn map_payload(
        &self,
        range: &ProductionPayloadRange,
    ) -> Result<Option<Arc<dyn MappedPayload>>, ProductionIngestionError> {
        self.maps.lock().unwrap().push(range.clone());
        Ok(self
            .mapping
            .as_ref()
            .map(|mapping| mapping.clone() as Arc<dyn MappedPayload>))
    }
}

type Ranges = Arc<Mutex<Vec<ProductionPayloadRange>>>;
type RowReads = Arc<Mutex<Vec<(u64, usize)>>>;

fn recording_source(length: Option<u64>) -> (RecordingSource, Ranges, Ranges, RowReads) {
    let maps = Arc::new(Mutex::new(Vec::new()));
    let reads = Arc::new(Mutex::new(Vec::new()));
    let row_reads = Arc::new(Mutex::new(Vec::new()));
    let mapping = length.map(|length| {
        Arc::new(SparseRows {
            length,
            reads: row_reads.clone(),
        })
    });
    (
        RecordingSource {
            mapping,
            maps: maps.clone(),
            reads: reads.clone(),
        },
        maps,
        reads,
        row_reads,
    )
}

fn range(metadata: &ModelTensorMetadata) -> ProductionPayloadRange {
    ProductionPayloadRange {
        identity: metadata.name.clone(),
        offset: metadata.offset_bytes.unwrap(),
        length: metadata.size_bytes.unwrap(),
        digest: metadata.digest.clone(),
    }
}

#[test]
fn maps_real_header_embedding_through_its_logical_name_and_reads_only_requested_rows() {
    let mut tensors = inventory();
    let original = tensors
        .iter_mut()
        .find(|t| t.name == "model.embedding.weight")
        .unwrap();
    original.digest = Some(ModelDigest::sha256(b"declared digest for forwarding"));
    let checkpoint = original.clone();
    let (inner, maps, reads, row_reads) = recording_source(checkpoint.size_bytes);
    let (logical, source) = prepare_pinned_mini_embedding_source(CONFIG, &tensors, inner).unwrap();
    let mut expected = checkpoint.clone();
    expected.name = "token_embedding".into();
    assert_eq!(logical, expected);

    let mapping = source.map_payload(&range(&logical)).unwrap().unwrap();
    assert_eq!(*maps.lock().unwrap(), [range(&checkpoint)]);
    let table = RowTable::new(mapping, 151_936, 1536, RowTableDType::Bf16).unwrap();
    let rows = table.read_rows(&[3, 0, 3]).unwrap();
    assert_eq!(&rows[..1536], vec![4.0; 1536]);
    assert_eq!(&rows[1536..3072], vec![1.0; 1536]);
    assert_eq!(&rows[3072..], vec![4.0; 1536]);
    assert_eq!(
        *row_reads.lock().unwrap(),
        [(3 * 3072, 3072), (0, 3072), (3 * 3072, 3072)]
    );
    assert!(reads.lock().unwrap().is_empty());
}

#[test]
fn rejects_fallback_malformed_ranges_and_wrong_mapping_lengths() {
    let tensors = inventory();
    let (inner, maps, reads, _) = recording_source(None);
    let (logical, source) = prepare_pinned_mini_embedding_source(CONFIG, &tensors, inner).unwrap();
    let expected = range(&logical);
    assert!(source.map_payload(&expected).unwrap().is_none());
    assert!(matches!(
        source.read_payload(&expected),
        Err(ProductionIngestionError::UnsupportedFormat { .. })
    ));
    assert_eq!(maps.lock().unwrap().len(), 1);
    assert!(reads.lock().unwrap().is_empty());
    for changed in [
        ProductionPayloadRange {
            offset: expected.offset + 1,
            ..expected.clone()
        },
        ProductionPayloadRange {
            length: expected.length - 1,
            ..expected.clone()
        },
        ProductionPayloadRange {
            digest: Some(ModelDigest::sha256(b"wrong")),
            ..expected.clone()
        },
    ] {
        assert!(source.map_payload(&changed).is_err());
        assert!(source.read_payload(&changed).is_err());
    }
    assert_eq!(maps.lock().unwrap().len(), 1);
    let other = ProductionPayloadRange {
        identity: "another.tensor".into(),
        ..expected.clone()
    };
    assert_eq!(source.read_payload(&other).unwrap(), [7]);
    assert_eq!(*reads.lock().unwrap(), [other]);

    let (inner, _, _, _) = recording_source(Some(expected.length - 1));
    let (_, source) = prepare_pinned_mini_embedding_source(CONFIG, &tensors, inner).unwrap();
    assert!(source.map_payload(&expected).is_err());
}

#[test]
fn rejects_conflicting_name_and_unpinned_inventory() {
    let mut tensors = inventory();
    let mut conflicting = tensors
        .iter()
        .find(|t| t.name == "model.embedding.weight")
        .unwrap()
        .clone();
    conflicting.name = "token_embedding".into();
    tensors.push(conflicting);
    assert!(
        prepare_pinned_mini_embedding_source(CONFIG, &tensors, recording_source(None).0).is_err()
    );
    tensors.pop();
    tensors
        .iter_mut()
        .find(|t| t.name == "model.embedding.weight")
        .unwrap()
        .shape[0] -= 1;
    assert!(
        prepare_pinned_mini_embedding_source(CONFIG, &tensors, recording_source(None).0).is_err()
    );
    assert!(
        prepare_pinned_mini_embedding_source(b"{}", &inventory(), recording_source(None).0)
            .is_err()
    );
}

#[test]
fn lm_head_preserves_transposed_storage_and_composes_with_embedding_adapter() {
    let mut tensors = inventory();
    let original = tensors
        .iter_mut()
        .find(|t| t.name == "lm_head.weight")
        .unwrap();
    original.digest = Some(ModelDigest::sha256(b"declared head digest"));
    let checkpoint = original.clone();
    let (inner, maps, reads, row_reads) = recording_source(checkpoint.size_bytes);
    let (head, inner) = prepare_pinned_mini_lm_head_source(CONFIG, &tensors, inner).unwrap();
    let (embedding, source) =
        prepare_pinned_mini_embedding_source(CONFIG, &tensors, inner).unwrap();
    let mut expected = checkpoint.clone();
    expected.name = "lm_head".into();
    expected.shape = vec![1536, 151_936];
    expected.layout = Some(magnetar_runtime::packed_weight::TRANSPOSED_STORAGE_LAYOUT.into());
    assert_eq!(head, expected);

    let mapping = source.map_payload(&range(&head)).unwrap().unwrap();
    assert_eq!(*maps.lock().unwrap(), [range(&checkpoint)]);
    let table =
        RowTable::new_transposed_storage(mapping, 1536, 151_936, RowTableDType::Bf16).unwrap();
    assert!(table.has_transposed_storage());
    assert_eq!((table.rows(), table.columns()), (151_936, 1536));
    let rows = table.read_rows(&[3, 0, 3]).unwrap();
    assert_eq!(&rows[..1536], vec![4.0; 1536]);
    assert_eq!(&rows[1536..3072], vec![1.0; 1536]);
    assert_eq!(&rows[3072..], vec![4.0; 1536]);
    assert_eq!(
        *row_reads.lock().unwrap(),
        [(3 * 3072, 3072), (0, 3072), (3 * 3072, 3072)]
    );
    assert!(source.map_payload(&range(&embedding)).unwrap().is_some());
    assert_eq!(maps.lock().unwrap()[1].identity, "model.embedding.weight");
    assert!(reads.lock().unwrap().is_empty());
}

#[test]
fn lm_head_rejects_bad_ranges_unavailable_and_conflicting_metadata() {
    let mut tensors = inventory();
    let (inner, maps, reads, _) = recording_source(None);
    let (head, source) = prepare_pinned_mini_lm_head_source(CONFIG, &tensors, inner).unwrap();
    let expected = range(&head);
    assert!(source.map_payload(&expected).unwrap().is_none());
    assert!(matches!(
        source.read_payload(&expected),
        Err(ProductionIngestionError::UnsupportedFormat { .. })
    ));
    for changed in [
        ProductionPayloadRange {
            offset: expected.offset + 1,
            ..expected.clone()
        },
        ProductionPayloadRange {
            length: expected.length - 1,
            ..expected.clone()
        },
        ProductionPayloadRange {
            digest: Some(ModelDigest::sha256(b"wrong")),
            ..expected.clone()
        },
    ] {
        assert!(source.map_payload(&changed).is_err());
        assert!(source.read_payload(&changed).is_err());
    }
    assert_eq!(maps.lock().unwrap().len(), 1);
    assert!(reads.lock().unwrap().is_empty());
    let (inner, _, _, _) = recording_source(Some(expected.length - 1));
    let (_, source) = prepare_pinned_mini_lm_head_source(CONFIG, &tensors, inner).unwrap();
    assert!(source.map_payload(&expected).is_err());
    let mut conflicting = tensors
        .iter()
        .find(|t| t.name == "lm_head.weight")
        .unwrap()
        .clone();
    conflicting.name = "lm_head".into();
    tensors.push(conflicting);
    assert!(
        prepare_pinned_mini_lm_head_source(CONFIG, &tensors, recording_source(None).0).is_err()
    );
    assert!(
        prepare_pinned_mini_lm_head_source(b"{}", &inventory(), recording_source(None).0).is_err()
    );
}
