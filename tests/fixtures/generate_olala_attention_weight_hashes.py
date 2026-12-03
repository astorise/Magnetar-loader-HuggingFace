"""Hash the pinned Olala attention weights after independent PyTorch conversion.

Usage: python generate_olala_attention_weight_hashes.py HEADER F32_RANGE BF16_RANGE OUTPUT

The source ranges are relative to the Safetensors data section. The input
files are authenticated against the recorded hashes; no model bytes are
written to the output fixture.
"""

import hashlib
import json
from pathlib import Path
import sys

import torch


HASHES = {
    "header": "81df2fdc92cc4faa6c66b9786d2103045c6b466a575b31f97151d64f653882f5",
    "f32": "589d98523668c2226beea57b4e69d073b8bd88d686672a32b1798d07c03366eb",
    "bf16": "90c8e3ac8d85c7e17d0bb8370d9d41cd66fa656996ab0322a42b467a8e94d03f",
}
NAMES = [
    "c_q.weight", "W_A_k.weight", "W_B_k.weight", "W_A_v.weight", "W_B_v.weight",
    "shift_proj_k.weight", "shift_proj_v.weight", "lambda_proj.weight",
    "q_norm.norm.weight", "k_norm.norm.weight", "softmax_scaler",
]


def checked(path, kind):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[kind]:
        raise ValueError(f"unexpected {kind} digest")
    return data


def main(header_path, f32_path, bf16_path, output_path):
    if sys.byteorder != "little":
        raise RuntimeError("reference generation requires a little-endian host")
    torch.set_num_threads(1)
    header = json.loads(checked(header_path, "header")[8:])
    regions = {
        "F32": (55_829_544, checked(f32_path, "f32"), torch.float32),
        "BF16": (11_481_542_688, checked(bf16_path, "bf16"), torch.bfloat16),
    }
    result = {}
    for suffix in NAMES:
        name = f"model.layers.4.mixer.{suffix}"
        entry = header[name]
        start, end = entry["data_offsets"]
        base, data, dtype = regions[entry["dtype"]]
        if not base <= start < end <= base + len(data):
            raise ValueError(f"missing bytes for {name}")
        values = torch.frombuffer(bytearray(data[start - base:end - base]), dtype=dtype)
        values = values.reshape(entry["shape"]).float()
        if not torch.isfinite(values).all():
            raise ValueError(f"non-finite checkpoint values for {name}")
        if values.ndim == 2:
            values = values.t()
        values = values.contiguous()
        raw = values.numpy().astype("<f4", copy=False).tobytes()
        result[name] = {"shape": list(values.shape), "sha256": hashlib.sha256(raw).hexdigest()}
    Path(output_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(result)} independently converted tensor hashes")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
