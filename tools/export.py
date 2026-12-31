#!/usr/bin/env python3
"""Export attention-lab weights to a single self-contained .tgpt binary
and generate reference logit fixtures using pure NumPy float32 inference.

Binary format (TGPT v1, little-endian):
  Header (32 bytes):
    char     magic[4]    = "TGPT"
    uint32   version     = 1
    uint32   vocab_size
    uint32   context
    uint32   n_layer
    uint32   n_head
    uint32   d_model
    uint32   vocab_len
  Vocab:
    uint8    vocab[vocab_len] (UTF-8), zero-padded to 4-byte boundary
  Tensors (canonical order, each starts on a 4-byte boundary):
    tok_emb.weight            [V, C]    float16
    pos_emb.weight            [T, C]    float16
    For l in 0..L-1:
      blocks.l.ln1.weight     [C]       float32
      blocks.l.attn.qkv       [3*C, C]  float16
      blocks.l.attn.proj      [C, C]    float16
      blocks.l.ln2.weight     [C]       float32
      blocks.l.mlp.fc         [4*C, C]  float16
      blocks.l.mlp.proj       [C, 4*C]  float16
    ln_f.weight               [C]       float32
"""

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np


def pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def load_attention_lab_tensor(raw: bytes, spec: dict) -> np.ndarray:
    dtype = np.dtype("<f2" if spec["dtype"] == "float16" else "<f4")
    count = math.prod(spec["shape"])
    arr = np.frombuffer(raw, dtype=dtype, count=count, offset=spec["offset"])
    return arr.reshape(spec["shape"])


def export_tgpt(manifest_path: Path, weights_path: Path, out_path: Path) -> tuple[dict, dict[str, np.ndarray]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw = weights_path.read_bytes()
    cfg = manifest["config"]
    vocab_bytes = manifest["vocab"].encode("utf-8")

    out = bytearray()
    out.extend(b"TGPT")
    out.extend(
        struct.pack(
            "<7I",
            1,
            cfg["vocab_size"],
            cfg["context"],
            cfg["n_layer"],
            cfg["n_head"],
            cfg["d_model"],
            len(vocab_bytes),
        )
    )
    out.extend(vocab_bytes)
    pad4(out)

    order = ["tok_emb.weight", "pos_emb.weight"]
    for l in range(cfg["n_layer"]):
        order.extend([
            f"blocks.{l}.ln1.weight",
            f"blocks.{l}.attn.qkv.weight",
            f"blocks.{l}.attn.proj.weight",
            f"blocks.{l}.ln2.weight",
            f"blocks.{l}.mlp.fc.weight",
            f"blocks.{l}.mlp.proj.weight",
        ])
    order.append("ln_f.weight")

    tensors_f32: dict[str, np.ndarray] = {}
    for name in order:
        spec = manifest["tensors"][name]
        arr = load_attention_lab_tensor(raw, spec)
        pad4(out)
        out.extend(arr.tobytes())
        tensors_f32[name] = arr.astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(out))
    return manifest, tensors_f32


def layer_norm(x: np.ndarray, gain: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gain


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * (x ** 3))))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def numpy_forward(ids: list[int], cfg: dict, w: dict[str, np.ndarray]) -> np.ndarray:
    T = len(ids)
    C = cfg["d_model"]
    H = cfg["n_head"]
    D = C // H
    x = w["tok_emb.weight"][ids] + w["pos_emb.weight"][:T]

    mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), k=1)

    for l in range(cfg["n_layer"]):
        n1 = layer_norm(x, w[f"blocks.{l}.ln1.weight"])
        qkv = n1 @ w[f"blocks.{l}.attn.qkv.weight"].T
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(T, H, D).transpose(1, 0, 2)
        k = k.reshape(T, H, D).transpose(1, 0, 2)
        v = v.reshape(T, H, D).transpose(1, 0, 2)
        scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(D) + mask
        att = softmax(scores, axis=-1)
        y = (att @ v).transpose(1, 0, 2).reshape(T, C)
        x = x + (y @ w[f"blocks.{l}.attn.proj.weight"].T)

        n2 = layer_norm(x, w[f"blocks.{l}.ln2.weight"])
        h = gelu_tanh(n2 @ w[f"blocks.{l}.mlp.fc.weight"].T)
        x = x + (h @ w[f"blocks.{l}.mlp.proj.weight"].T)

    x = layer_norm(x, w["ln_f.weight"])
    return (x @ w["tok_emb.weight"].T).astype(np.float32)


def export_reference_fixtures(
    vectors_path: Path,
    cfg: dict,
    tensors_f32: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    vectors = json.loads(vectors_path.read_text(encoding="utf-8"))
    cases = vectors["cases"]
    V = cfg["vocab_size"]

    buf = bytearray()
    buf.extend(b"TREF")
    buf.extend(struct.pack("<3I", 1, len(cases), V))

    max_torch_diff = 0.0
    for case in cases:
        ids = [int(i) for i in case["ids"]]
        np_logits = numpy_forward(ids, cfg, tensors_f32)
        rows = sorted(int(r) for r in case["logits"].keys())
        buf.extend(struct.pack("<2I", len(ids), len(rows)))
        buf.extend(struct.pack(f"<{len(ids)}i", *ids))
        for r in rows:
            torch_row = np.array(case["logits"][str(r)], dtype=np.float32)
            np_row = np_logits[r]
            max_torch_diff = max(max_torch_diff, float(np.max(np.abs(np_row - torch_row))))
            buf.extend(struct.pack("<I", r))
            buf.extend(np_row.astype("<f4").tobytes())
            buf.extend(torch_row.astype("<f4").tobytes())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(buf))
    print(f"Wrote reference fixtures to {out_path} ({len(buf):,} bytes)")
    print(f"NumPy (fp16 weights) vs PyTorch (fp32 weights) max abs logit diff: {max_torch_diff:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=Path("/workspace/research/repos/attention-lab"),
        help="Path to attention-lab repository",
    )
    parser.add_argument("--out", type=Path, default=Path("model/sherlock.tgpt"))
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures/reference.bin"))
    args = parser.parse_args()

    manifest, tensors = export_tgpt(
        args.src / "docs" / "model" / "manifest.json",
        args.src / "docs" / "model" / "weights.bin",
        args.out,
    )
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} bytes, {manifest['params']:,} params)")
    export_reference_fixtures(
        args.src / "tests" / "vectors.json",
        manifest["config"],
        tensors,
        args.fixtures,
    )


if __name__ == "__main__":
    main()
