# Nemotron Nano metadata fixtures

`nemotron-nano-config.json` is the configuration at NVIDIA's immutable
`fe4143e388795a58a92974891b2e45092a53dc1d` revision; its SHA-256 is
`dd9fa380ac107b0477db5a26108db9febe6378e7bb3966a107944853ec4f76f8`.

`nano-mamba2-headers.json` copies the metadata-only fixture from
`Magnetar-component-Nemotron` (`tests/fixtures/nano-mamba2-headers.json`).
It records names, shapes and storage dtypes for all 184 Mamba-2 tensors
from the same checkpoint and the hashes of the 12 source Safetensors
headers. It contains neither weight bytes nor offsets.

These fixtures validate a partial mapping only; they do not establish
checkpoint authenticity, full-model execution, BF16 arithmetic or GPU support.