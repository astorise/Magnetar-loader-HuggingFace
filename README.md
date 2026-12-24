# magnetar-loader-huggingface

## Purpose

The first external, pinned production Model Artifact ingestor for the
[Magnetar](https://github.com/astorise/Magnetar) local AI Runtime
(`implement-production-qwen-model-loading`). Implements
`magnetar-runtime`'s generic `ProductionModelArtifactIngestor` contract for
Hugging Face-style Qwen bundles: real `config.json` parsing, real
`tokenizer.json`-backed tokenization, single-file and sharded Safetensors
weight discovery (composing the real `magnetar-format-safetensors`
parser), and `tokenizer_config.json`/`generation_config.json`
normalization.

## Status

**Real implementation**, not a fixture. `src/config.rs` parses real
Hugging Face `config.json` bytes into `magnetar-runtime`'s generic
`ModelArchitectureConfig`, rejecting missing/zero/inconsistent
architecture values structurally (invalid head/KV-head relationships,
non-dividing `head_dim` derivation, non-positive `rope_theta`, ...).
`src/weights.rs` reuses the real `magnetar-format-safetensors` parser for
both single-file `model.safetensors` and Hugging Face-style sharded
`model.safetensors.index.json` + `model-*-of-*.safetensors` bundles,
cross-checking the index against real parsed shard inventories, and
exposes a bounded, on-demand `ProductionArtifactPayloadSource` that reads
exactly one tensor's bytes per call rather than holding a whole weight
file in memory. `src/tokenizer.rs` loads a real tokenizer through the
`tokenizers` crate (kept out of `magnetar-runtime` entirely -- this crate
is the only place in the workspace that depends on it), validating
vocabulary size against the model's declared `vocab_size`.

`discover_raw_safetensors` exposes the original tensor names, shapes, storage
types and bounded payload access for conventional single-file or indexed
sharded checkpoints. `inspect_safetensors_file` does the same for an explicitly
named file inside an authorized bundle, such as an adapter checkpoint. These
APIs do not apply decoder-specific naming or transposition, decode weights,
or establish trust: the caller must authenticate the artifact and validate
the model-specific inventory before using the bytes. Observed file or shard
digests can be compared with an independently trusted digest; computing one
is not itself authentication. Source files must remain unchanged while their
payloads are read.

For the byte-exact pinned Olala mini configuration, `olala_mamba_weights`
validates one Mamba-3 layer's checkpoint metadata and decodes its BF16/F32
weights to the portable mixer's F32 layouts, including head/rank permutation.
It requires an independently authorized source and does not ingest the rest
of the checkpoint or enable generic Olala loading.
`olala_attention_weights` applies the same bounded range checks and F32
conversion to the eleven differential-attention tensors of each pinned
attention layer, including the checkpoint's projection transpositions. This
is a partial weight mapping; it does not load the complete model or qualify
native BF16 or GPU execution.

`olala_block_weights` validates names, storage types, shapes and ranges for
the pinned mini's non-mixer weights, including its embeddings, geodesic
scalars and expert matrices. Its F32 reader is bounded to 67,108,864 elements
per tensor and rejects larger embeddings and expert matrices before reading
them. `map_experts` instead maps the source once and reads and converts one
expert at a time, without falling back to a full-tensor read.
`map_lm_head_rows` maps the pinned head as stored `[vocabulary, hidden]`
BF16 rows without reading the full tensor. A consumer still needs a row-wise
projection: this does not create the transposed graph weight or run the model.
`prepare_pinned_mini_lm_head_source` instead provides logical graph metadata
with transposed storage and a mapped-only source for Runtime materialization.
It can be composed with the token-embedding adapter; it does not select or
execute the LM head in a production graph.
Provider integration of mapped experts remains unqualified.

`src/fp8.rs` supports E4M3FN weights with F32 block scales and the declared
dynamic FP8 configuration. It validates weight and scale geometry, including
scales in another shard, and converts on demand before graph loading. The
conversion is tested against PyTorch for every byte value and partial tiles;
tiny synthetic Llama and DeepSeek fixtures match Transformers logits after
F32 dequantization. Dynamic activation quantization, a released Kimi
checkpoint and hardware FP8 execution remain unqualified.

`src/gptq.rs` and `src/awq.rs` keep a 4-bit projection packed when each
group covers whole blocks of 32 input channels (a `group_size` that is a
multiple of 32 and, for GPTQ, `desc_act: false`). A symmetric GPTQ projection
(`sym: true`) is served as `Q4_0` blocks, 4.5 bits a value; an AWQ or
asymmetric GPTQ one as `Q4Zp` blocks, which also hold each group's
zero-point, 5 bits a value. Both hold the same values to the bit. Any other
GPTQ or AWQ projection, and BitsAndBytes ones (`src/bnb.rs`), is dequantized
to F32 on read. GPTQ zero-points are read as the configuration's
`checkpoint_format` stores them (`gptq` or `gptq_v2`).

Parsing/normalizing a bundle never grants trust: the `ModelManifest` this
crate produces still goes through `magnetar-runtime`'s own
`ModelManifest::validate` and `ModelTrustStore::evaluate` like any other
manifest before Model Loading may materialize anything from it.

## Governing contract

[`production-model-ingestion`](https://github.com/astorise/Magnetar/blob/main/openspec/changes/implement-production-qwen-model-loading/specs/production-model-ingestion/spec.md)
in the main Magnetar repository's OpenSpec change set defines the generic
Runtime-owned contract this crate implements.

## Relationship to magnetar-runtime

`magnetar-runtime` never imports this crate (enforced by CI's
`submodule-integration` dependency guard, extended to cover
`magnetar-loader-*` crates). An embedder registers a `HuggingFaceIngestor`
instance with `magnetar-runtime`'s generic `ProductionIngestionRegistry`;
Runtime performs every trust, memory, component, residency,
materialization, and readiness decision from there. It is pinned into the
main Magnetar repository as a git submodule at `loaders/huggingface`.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on every push to
`main`. It calls the Module CI workflow that the main
[Magnetar](https://github.com/astorise/Magnetar) repository defines once for
all module repositories
([`submodule-ci.yml`](https://github.com/astorise/Magnetar/blob/main/.github/workflows/submodule-ci.yml)):
formatting, Clippy with warnings denied, tests with the committed `Cargo.lock`, and `cargo-deny`.

The crate is built inside a Magnetar checkout, at `loaders/huggingface`, with the Rust
toolchain Magnetar pins. The Magnetar revision is the branch named like this
repository's branch when Magnetar has one, otherwise Magnetar's `main`; the
first step of each run prints which one was used. A change that spans both
repositories is validated by pushing the Magnetar branch first, then a branch
of the same name here.

`formats/safetensors`, which this crate depends on by relative path, is checked out at
the commit that Magnetar revision pins.

A test failure that names `Cargo.lock` means the Runtime's dependency set
changed in Magnetar; refresh the lockfile with `cargo update -w` from this
crate's directory inside a Magnetar checkout.

To reproduce the checks locally, from a Magnetar checkout with this
repository at its submodule path:

```bash
cargo fmt --manifest-path loaders/huggingface/Cargo.toml -- --check
cargo clippy --locked --manifest-path loaders/huggingface/Cargo.toml --all-targets -- -D warnings
cargo test --locked --manifest-path loaders/huggingface/Cargo.toml
cargo deny --manifest-path loaders/huggingface/Cargo.toml check
```
