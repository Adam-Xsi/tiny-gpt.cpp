# tiny-gpt.cpp

[![CI](https://github.com/Adam-Xsi/tiny-gpt.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/Adam-Xsi/tiny-gpt.cpp/actions/workflows/ci.yml)

A dependency-free C++20 inference engine for the 813,568-parameter character-level GPT trained in [attention-lab](https://github.com/Adam-Xsi/attention-lab), with a WebAssembly demo that runs live in the browser.

**Live demo:** [adam-xsi.github.io/tiny-gpt.cpp](https://adam-xsi.github.io/tiny-gpt.cpp/)

## Why

Training a small transformer in PyTorch is one step; running it from scratch in C++ with zero ML frameworks, verifying numerical parity against Python, and compiling the same code to a 31 KB WebAssembly binary makes every operation explicit: embeddings, pre-LayerNorm, causal multi-head self-attention with KV caching, 4x GELU MLP, and sampling.

## Quick start

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

./build/tiny-gpt --model model/sherlock.tgpt --prompt "My dear Watson, " --n 200 --seed 42
```

CLI options:

- `--model <path>` - path to `.tgpt` weights (default: `model/sherlock.tgpt`)
- `--prompt <text>` - starting text (default: `"My dear Watson, "`)
- `--n <int>` - number of characters to generate (default: `200`)
- `--temp <float>` - sampling temperature, `0` for greedy (default: `0.8`)
- `--top-k <int>` - top-k filtering, `0` disables (default: `0`)
- `--seed <uint64>` - RNG seed for deterministic sampling (default: `42`)

To run the benchmark against the pure Python/NumPy reference:

```bash
python3 tools/bench.py --tokens 200 --runs 7
```

To rebuild the WebAssembly demo (requires Emscripten):

```bash
bash tools/build_wasm.sh
python3 -m http.server -d docs 8000
```

## Results

All measurements below were taken on an 8-core Intel Xeon x86_64 Linux machine (single-threaded inference, GCC 14.2.0 `-O3`, Python 3.13.5, NumPy 2.5.5).

### Numerical parity

Tested by `ctest` across three fixed prompts from `attention-lab` (lengths 1, 27, and 128 characters) at start, middle, and final positions:

| Comparison | Max abs logit diff | Tolerance |
| --- | --- | --- |
| C++20 vs NumPy fp32 (same `.tgpt` weights) | `7.87e-6` | `< 1e-4` |
| C++20 vs PyTorch fp32 (pre-fp16 checkpoint) | `3.57e-3` | `< 5e-3` |

Incremental 1-token `forward_step` matches full-sequence `forward_sequence` with `0.0` difference, and prefix cache reuse matches a fresh forward pass with `0.0` difference.

### Throughput

Workload: prompt `"My dear Watson, "`, generate 200 characters, median of 7 runs after 1 warmup run.

| Runtime | Median time (200 chars) | Throughput | Speedup |
| --- | --- | --- | --- |
| Python / NumPy (KV cache) | 288.71 ms | 692.7 tok/s | 1.00x |
| **C++20 (`-O3`, single-threaded)** | **101.19 ms** | **1,976.5 tok/s** | **2.85x** |

### Sample output

`./build/tiny-gpt --model model/sherlock.tgpt --prompt "My dear Watson, " --n 200 --seed 42`:

> My dear Watson, who was a blind. I confessed him that he had no more to whom his good fishing. We were left to the colour of the young man peeped at the bell. She was evident that he would get at the other door of th

## Architecture and format

| | |
| --- | --- |
| Model | GPT-2 decoder-only transformer: pre-LayerNorm (no bias), causal multi-head self-attention, 4x MLP with tanh-GELU, tied token/output embeddings |
| Size | 4 layers, 4 heads, `d_model = 128` (32 per head), context 128 characters, vocabulary 75 characters |
| Parameters | 813,568 |
| Weights file | `model/sherlock.tgpt` (1,629,548 bytes, `TGPT` v1 binary: 32-byte header + vocab + float16 matrices + float32 LayerNorm gains) |
| WebAssembly | `docs/tiny_gpt.wasm` (31 KB) + `docs/tiny_gpt.js` (6.9 KB) |
| Dependencies | C++20 standard library only |

```
include/tiny_gpt.hpp       public C++20 API (Model, Session)
src/tiny_gpt.cpp           inference engine, KV cache, float16 loader, sampler
src/main.cpp               CLI
src/bench.cpp              C++ throughput benchmark
tests/test_tiny_gpt.cpp    CTest parity, cache, sliding window, and sampling tests
tools/export.py            exports attention-lab weights to .tgpt and reference.bin
tools/bench.py             Python/NumPy reference benchmark and comparison runner
tools/build_wasm.sh        Emscripten build script for docs/
wasm/wasm_api.cpp          C ABI exports for WebAssembly
docs/                      static GitHub Pages demo
```

## License

MIT License. See [LICENSE](LICENSE). The model weights were trained in [attention-lab](https://github.com/Adam-Xsi/attention-lab) on public-domain Sherlock Holmes novels by Arthur Conan Doyle.
