#!/usr/bin/env python3
"""Benchmark C++ tiny-gpt against a pure Python/NumPy KV-cache reference
on the exact same prompt, token count, and .tgpt weights.
"""

import argparse
import math
import platform
import statistics
import struct
import subprocess
import time
from pathlib import Path

import numpy as np


def load_tgpt(path: Path) -> tuple[dict, str, dict[str, np.ndarray]]:
    raw = path.read_bytes()
    if raw[:4] != b"TGPT":
        raise ValueError("Invalid TGPT magic")
    version, V, T, L, H, C, vocab_len = struct.unpack_from("<7I", raw, 4)
    if version != 1:
        raise ValueError(f"Unsupported version {version}")
    offset = 32
    vocab = raw[offset : offset + vocab_len].decode("utf-8")
    offset += vocab_len

    def align4(o: int) -> int:
        return (o + 3) & ~3

    def take(shape: tuple[int, ...], dtype: str) -> np.ndarray:
        nonlocal offset
        offset = align4(offset)
        dt = np.dtype("<f2" if dtype == "f16" else "<f4")
        count = math.prod(shape)
        arr = np.frombuffer(raw, dtype=dt, count=count, offset=offset).astype(np.float32)
        offset += count * dt.itemsize
        return arr.reshape(shape)

    w: dict[str, np.ndarray] = {
        "tok": take((V, C), "f16"),
        "pos": take((T, C), "f16"),
    }
    for l in range(L):
        w[f"l{l}.ln1"] = take((C,), "f32")
        w[f"l{l}.qkv"] = take((3 * C, C), "f16")
        w[f"l{l}.proj"] = take((C, C), "f16")
        w[f"l{l}.ln2"] = take((C,), "f32")
        w[f"l{l}.fc"] = take((4 * C, C), "f16")
        w[f"l{l}.fc2"] = take((C, 4 * C), "f16")
    w["lnf"] = take((C,), "f32")
    cfg = {"V": V, "T": T, "L": L, "H": H, "C": C, "D": C // H}
    return cfg, vocab, w


def layer_norm(x: np.ndarray, gain: np.ndarray) -> np.ndarray:
    mean = x.mean()
    var = ((x - mean) ** 2).mean()
    return (x - mean) / math.sqrt(float(var) + 1e-5) * gain


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * (x ** 3))))


class NumpySession:
    def __init__(self, cfg: dict, vocab: str, w: dict[str, np.ndarray]) -> None:
        self.cfg = cfg
        self.vocab = vocab
        self.c2i = {ch: i for i, ch in enumerate(vocab)}
        self.w = w
        self.reset()

    def reset(self) -> None:
        L, T, C = self.cfg["L"], self.cfg["T"], self.cfg["C"]
        self.k_cache = [np.zeros((T, C), dtype=np.float32) for _ in range(L)]
        self.v_cache = [np.zeros((T, C), dtype=np.float32) for _ in range(L)]
        self.ids: list[int] = []

    def step(self, pos: int, tok_id: int) -> np.ndarray:
        c = self.cfg
        H, C, D = c["H"], c["C"], c["D"]
        inv_sqrt_d = 1.0 / math.sqrt(D)
        w = self.w
        x = w["tok"][tok_id] + w["pos"][pos]

        for l in range(c["L"]):
            n1 = layer_norm(x, w[f"l{l}.ln1"])
            qkv = w[f"l{l}.qkv"] @ n1
            q, k, v = qkv[:C], qkv[C : 2 * C], qkv[2 * C :]
            self.k_cache[l][pos] = k
            self.v_cache[l][pos] = v

            attn_out = np.empty(C, dtype=np.float32)
            ks = self.k_cache[l][: pos + 1]
            vs = self.v_cache[l][: pos + 1]
            for h in range(H):
                s = h * D
                e = s + D
                scores = (ks[:, s:e] @ q[s:e]) * inv_sqrt_d
                scores -= scores.max()
                probs = np.exp(scores)
                probs /= probs.sum()
                attn_out[s:e] = probs @ vs[:, s:e]

            x = x + (w[f"l{l}.proj"] @ attn_out)
            n2 = layer_norm(x, w[f"l{l}.ln2"])
            h_mlp = gelu_tanh(w[f"l{l}.fc"] @ n2)
            x = x + (w[f"l{l}.fc2"] @ h_mlp)

        x = layer_norm(x, w["lnf"])
        return w["tok"] @ x

    def generate(self, prompt: str, n_tokens: int, temperature: float = 0.8, seed: int = 42) -> str:
        rng = np.random.default_rng(seed)
        T = self.cfg["T"]
        ids = [self.c2i[ch] for ch in prompt if ch in self.c2i]
        logits = None
        for i, tid in enumerate(ids):
            self.ids.append(tid)
            logits = self.step(i, tid)

        out: list[str] = []
        for step_i in range(n_tokens):
            scaled = logits / temperature
            scaled -= scaled.max()
            probs = np.exp(scaled)
            probs /= probs.sum()
            nxt = int(rng.choice(len(probs), p=probs))
            out.append(self.vocab[nxt])
            if step_i + 1 < n_tokens:
                if len(self.ids) == T:
                    drop = max(1, T // 4)
                    kept = self.ids[drop:]
                    self.ids = []
                    for i, tid in enumerate(kept):
                        self.ids.append(tid)
                        self.step(i, tid)
                pos = len(self.ids)
                self.ids.append(nxt)
                logits = self.step(pos, nxt)
        return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("model/sherlock.tgpt"))
    parser.add_argument("--cpp-bin", type=Path, default=Path("build/tiny-gpt-bench"))
    parser.add_argument("--tokens", type=int, default=200)
    parser.add_argument("--runs", type=int, default=7)
    args = parser.parse_args()

    cfg, vocab, w = load_tgpt(args.model)
    sess = NumpySession(cfg, vocab, w)
    prompt = "It was a cold night in London, and "

    # Warmup
    sess.reset()
    sess.generate(prompt, args.tokens)

    py_times_ms: list[float] = []
    for _ in range(args.runs):
        sess.reset()
        t0 = time.perf_counter()
        sess.generate(prompt, args.tokens)
        t1 = time.perf_counter()
        py_times_ms.append((t1 - t0) * 1000.0)

    py_med_ms = statistics.median(py_times_ms)
    py_tok_s = args.tokens / (py_med_ms / 1000.0)

    print(f"Platform: {platform.system()} {platform.machine()} | Python {platform.python_version()} | NumPy {np.__version__}")
    print(f"Workload: prompt={prompt!r}, generate {args.tokens} chars, median of {args.runs} runs (after warmup)")
    print(f"Python/NumPy: {py_med_ms:7.2f} ms  ({py_tok_s:7.1f} tok/s)")

    if args.cpp_bin.exists():
        res = subprocess.run(
            [str(args.cpp_bin), str(args.model), str(args.tokens), str(args.runs)],
            check=True,
            capture_output=True,
            text=True,
        )
        parts = dict(kv.split("=") for kv in res.stdout.strip().split())
        cpp_med_ms = float(parts["cpp_median_ms"])
        cpp_tok_s = float(parts["cpp_tok_s"])
        print(f"C++20 (-O3):  {cpp_med_ms:7.2f} ms  ({cpp_tok_s:7.1f} tok/s)")
        print(f"Speedup:      {cpp_tok_s / py_tok_s:.2f}x")
    else:
        print(f"C++ benchmark binary not found at {args.cpp_bin}; build first with cmake.")


if __name__ == "__main__":
    main()
