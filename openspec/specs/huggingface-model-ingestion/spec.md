# huggingface-model-ingestion Specification

## Purpose
TBD - created by archiving change support-gptq-quantized-huggingface-ingestion. Update Purpose after archive.
## Requirements
### Requirement: Hugging Face Ingestion Serves Supported GPTQ Projections

The Hugging Face ingestor SHALL serve a 4-bit GPTQ-quantized projection (a raw tensor quadruple sharing one module prefix: `<prefix>.qweight`, `<prefix>.qzeros`, `<prefix>.scales`, `<prefix>.g_idx`) as one tensor of its already Runtime-oriented `[in_features, out_features]` logical shape, never as the four raw tensors, and SHALL keep it out of this ingestor's own `nn.Linear`-storage-convention transpose. The tensor SHALL be one of:

- `Q4_0` blocks along the input dimension, declared with transposed storage, when the blocks hold the projection exactly: every zero-point is 8, and each 32 consecutive input channels are in one group. The codes and the `f16` scales SHALL be copied without a rounding, so that the blocks dequantize to the same `F32` values to the bit.
- `Q4Zp` blocks, laid out and declared the same way, when each 32 consecutive input channels are in one group and not every zero-point is 8. Each block SHALL also hold its group's zero-point, and SHALL dequantize to the same `F32` values to the bit.
- `F32`, dequantized, otherwise, whose quantization metadata names GPTQ as what was dequantized.

The ingestor SHALL read the zero-points as the bundle's `quantization_config.checkpoint_format` stores them: less one, in four bits, so that a stored 15 is 0, for `gptq` or when no format is named; as they are for `gptq_v2`. Any other format named by a `gptq` bundle SHALL be rejected with an error that names it.

A bit width other than 4, a scale that is not finite, and a projection whose bytes no longer match the form it was declared in SHALL be rejected with a structured error.

#### Scenario: A symmetric GPTQ projection stays packed

- **GIVEN** a projection quantized with `sym: true`, `desc_act: false` and a `group_size` that is a multiple of 32
- **WHEN** its bundle is ingested
- **THEN** the returned tensor declares `Q4` storage and the transposed layout, its payload is `in_features / 32` blocks of 18 bytes for each output channel, and Model Loading offers it to the Provider as a packed `Q4_0` weight

#### Scenario: An asymmetric GPTQ projection stays packed

- **GIVEN** a projection quantized with `sym: false`, `desc_act: false` and a `group_size` that is a multiple of 32
- **WHEN** its bundle is ingested
- **THEN** the returned tensor declares `Q4Zp` storage and the transposed layout, with no quantization metadata, its payload is `in_features / 32` blocks of 20 bytes for each output channel, and Model Loading offers it to the Provider as a packed `Q4Zp` weight

#### Scenario: Both checkpoint formats give the same projection

- **WHEN** the same projection is written as `gptq`, its zero-points stored less one, and as `gptq_v2`, its zero-points stored as they are
- **THEN** both bundles give the same tensor, to the bit

#### Scenario: A GPTQ projection no block holds is dequantized

- **WHEN** a GPTQ projection has a group that covers part of a block, input channels scattered over the groups, or a number of input channels that is not a multiple of 32
- **THEN** the returned tensor's storage dtype is `F32`, its quantization metadata names GPTQ, and reading its payload returns the dequantized values

#### Scenario: A GPTQ projection is not transposed a second time

- **WHEN** a GPTQ-quantized projection is also a name this ingestor's existing `nn.Linear`-storage-convention transpose would otherwise match
- **THEN** its own already-correct `[in_features, out_features]` orientation is preserved, not swapped again

#### Scenario: An unsupported GPTQ bit width fails closed

- **WHEN** a GPTQ-quantized projection's declared packing implies a bit width other than 4
- **THEN** ingestion fails with a structured error naming the unsupported bit width, rather than producing silently incorrect values

#### Scenario: A bundle with no GPTQ tensors ingests unaffected

- **WHEN** a Hugging Face bundle's tensors are entirely unquantized
- **THEN** ingestion proceeds normally, unaffected by GPTQ support existing for other bundles

### Requirement: Hugging Face Ingestion Serves Supported AWQ Projections

The Hugging Face ingestor SHALL serve a 4-bit AWQ (GEMM-kernel) quantized projection (a raw tensor triple sharing one module prefix: `<prefix>.qweight`, `<prefix>.qzeros`, `<prefix>.scales`, with no `<prefix>.g_idx` sibling) as one tensor of its already Runtime-oriented `[in_features, out_features]` logical shape, never as the three raw tensors, and SHALL keep it out of this ingestor's own `nn.Linear`-storage-convention transpose. The tensor SHALL be one of:

- `Q4Zp` blocks along the input dimension, declared with transposed storage and no quantization metadata, when every group covers whole blocks of 32 input channels. The codes, zero-points and `f16` scales SHALL be copied without a rounding, so that the blocks dequantize to the same `F32` values to the bit.
- `F32`, dequantized, otherwise, whose quantization metadata names AWQ as what was dequantized.

The ingestor SHALL read the packing from the bundle's `quantization_config.version`: `gemm`, in any case, or none named. Any other version named by an `awq` bundle SHALL be rejected with an error that names it, since the tensors of a square projection have as many elements in the `gemv` layout. A bit width other than 4 and a scale that is not finite SHALL be rejected with a structured error.

#### Scenario: An AWQ projection of whole-block groups stays packed

- **GIVEN** an AWQ-quantized projection whose `group_size` is a multiple of 32
- **WHEN** its bundle is ingested
- **THEN** the returned tensor declares `Q4Zp` storage and the transposed layout, its payload is `in_features / 32` blocks of 20 bytes for each output channel, and Model Loading offers it to the Provider as a packed `Q4Zp` weight

#### Scenario: An AWQ projection no block holds is dequantized

- **WHEN** a Hugging Face bundle declares a projection as an AWQ-quantized `.qweight`/`.qzeros`/`.scales` triple with no `.g_idx` sibling, whose groups do not cover whole blocks
- **THEN** the returned tensor's storage dtype is `F32`, its shape is `[in_features, out_features]`, its quantization metadata names AWQ, and reading its payload returns the real dequantized values

#### Scenario: Another AWQ packing is refused

- **WHEN** a bundle's `quantization_config` declares `quant_method: awq` and `version: gemv`
- **THEN** ingestion fails with an error that names `gemv`, before any tensor is read

#### Scenario: An AWQ projection is not transposed a second time

- **WHEN** an AWQ-quantized projection is also a name this ingestor's existing `nn.Linear`-storage-convention transpose would otherwise match
- **THEN** its own already-correct `[in_features, out_features]` orientation is preserved, not swapped again

#### Scenario: A GPTQ-quantized bundle is not misinterpreted as AWQ

- **GIVEN** a `.qweight` tensor with a `.g_idx` sibling (GPTQ's own disambiguating signal)
- **WHEN** the bundle is ingested
- **THEN** it is read as GPTQ, not AWQ, regardless of the two schemes' otherwise-identical `.qweight`/`.qzeros`/`.scales` naming

---

### Requirement: Hugging Face Ingestion Dequantizes Supported BitsAndBytes Projections

The Hugging Face ingestor SHALL dequantize a 4-bit BitsAndBytes (NF4/FP4) quantized projection -- identified by a `<prefix>.weight` tensor with a `<prefix>.weight.absmax` sibling, and a real `<prefix>.weight.quant_state.bitsandbytes__nf4` JSON blob declaring the projection's true logical shape and block size(s) -- to `F32`, at its real `[out_features, in_features]` logical shape (`nn.Linear`'s own storage convention), before that projection's shape/layout normalization runs, and SHALL report that projection's dequantized `F32` storage dtype and byte size, and BitsAndBytes as the quantization that was undone, in the returned Model Artifact. A codebook other than 16 values (i.e. not 4-bit) SHALL be rejected with a structured error rather than silently mis-decoded. Both single-level and double-quantized (`absmax` itself quantized) encodings SHALL be supported.

#### Scenario: A BitsAndBytes-quantized projection dequantizes before materialization

- **WHEN** a Hugging Face bundle declares a projection as a BitsAndBytes-quantized `.weight` tensor with an `.absmax` sibling and a real `quant_state` JSON blob
- **THEN** the returned tensor's storage dtype is `F32`, its shape matches the real logical shape the `quant_state` blob declares, its quantization metadata names BitsAndBytes, and reading its payload returns the real dequantized values

#### Scenario: A BitsAndBytes-dequantized projection still transposes normally

- **WHEN** a BitsAndBytes-quantized projection is also a name this ingestor's existing `nn.Linear`-storage-convention transpose matches
- **THEN** it is transposed the same way a plain, unquantized weight of the same name would be -- unlike a GPTQ or AWQ projection, which is excluded from that transpose

#### Scenario: A bundle with no quantized tensors of any supported scheme ingests unaffected

- **WHEN** a Hugging Face bundle's tensors are entirely unquantized
- **THEN** ingestion proceeds normally, unaffected by GPTQ/AWQ/BitsAndBytes support existing for other bundles

### Requirement: Hugging Face Ingestion Derives A Layered Decoder's Packed Tensors

Hugging Face ingestion SHALL derive the tensors a layered decoder's Model Component requests from its packed tensors:
- **Per-layer input tables:** each layer's slice of `embed_tokens_per_layer` (columns) and `per_layer_model_projection` (rows).
- **Routed experts:** the stacked gate and up projections from `experts.gate_up_proj`, and the stacked down projection from `experts.down_proj`.
- **Router:** `router.proj` with `router.scale` and `hidden^-0.5` folded in, as `f32`, and `router.per_expert_scale`.

It SHALL refuse packed tensors that disagree with `config.json`, and SHALL fold no factor into any other weight.

#### Scenario: Per-layer embedding slice
- **WHEN** a bundle packs 2 layers of 2 per-layer input values into `embed_tokens_per_layer`
- **THEN** `layers.1.per_layer_embedding` holds columns 2 and 3 of every row

#### Scenario: Experts that disagree with the configuration
- **WHEN** `experts.gate_up_proj` holds a different expert count from `config.json`'s
- **THEN** ingestion fails with malformed metadata

### Requirement: Hugging Face Ingestion Reads Latent Attention, YaRN And Routed Expert Layers

Hugging Face ingestion SHALL read a `config.json` that declares a `kv_lora_rank` as multi-head latent attention, a `yarn` rope scaling as YaRN, and routed experts after `first_k_dense_replace` dense layers with their scoring, groups, scaling factor and selection bias, and SHALL split the checkpoint's fused latent-attention projections by rows and stack its experts stored one by one into the tensors the Model Component requests.

The query projection (`q_proj`, or `q_b_proj` after a low-rank query) stores each head's position-independent rows before its rotated rows; `kv_a_proj_with_mqa` stores the latent's rows before the shared rotated key's; `kv_b_proj` stores each head's key rows before its value rows. Row splits copy bytes. A layer missing a projection, a projection of the wrong shape, latent projections without a declared `kv_lora_rank`, and experts that are missing or differ in shape are refused.

#### Scenario: A DeepSeek-V2-Lite configuration
- **WHEN** the loader parses DeepSeek-V2-Lite's `config.json`
- **THEN** it declares latent attention with no low-rank query, a 512-wide latent, 128 + 64-wide query and key heads and 128-wide values, 16 K/V heads of 192, YaRN with factor 40 over 4096 positions and `mscale_all_dim` 0.707, a dense first layer, 64 experts of width 1408 with 6 per token and two shared experts summed to 2816, and softmax routing without groups

#### Scenario: Split projections reproduce the checkpoint's own computation
- **WHEN** a random tiny `DeepseekV2ForCausalLM` saved by transformers 5.23, with or without a low-rank query, is ingested
- **THEN** each derived projection gives the model's own query, latent, key, value, output, expert, shared-expert and router results on the same input (equal, or within 1e-10 for the summed experts)

### Requirement: Hugging Face Ingestion Keeps Only A Multimodal Bundle's Text Decoder

Hugging Face ingestion SHALL ingest a bundle whose `config.json` nests the decoder under `text_config` as that text decoder: the layout comes from `text_config`, the Artifact family is the bundle's own `model_type`, and tensors under the vision and audio towers, their embedders (`model.embed_vision.`, `model.embed_audio.`, `model.vision_embedder.`) and the multimodal projector stay out of the text inventory.

#### Scenario: A unified bundle
- **WHEN** the loader parses the `config.json` of `gemma-4-12B-it`, which declares `gemma4_unified`
- **THEN** the family is `gemma4_unified`, every sixth layer attends over the whole context with 512-wide heads, one K/V head, V derived from K, RoPE base 1e6 and a quarter of the head rotated, and the other layers slide over 1024 tokens with 256-wide heads, eight K/V heads and RoPE base 1e4

#### Scenario: The image-patch embedder
- **WHEN** the bundle stores `model.vision_embedder.patch_dense.weight`
- **THEN** the tensor is not part of the text inventory
