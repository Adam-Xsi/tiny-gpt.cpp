#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p docs

em++ -O3 -std=c++20 -Wall -Wextra -Werror \
  -Iinclude \
  src/tiny_gpt.cpp wasm/wasm_api.cpp \
  -s MODULARIZE=1 \
  -s EXPORT_NAME=createTinyGPT \
  -s ALLOW_MEMORY_GROWTH=1 \
  -s ENVIRONMENT=web \
  -s FILESYSTEM=0 \
  -s EXPORTED_FUNCTIONS='["_tgpt_init","_tgpt_reset","_tgpt_prefill","_tgpt_step","_tgpt_free","_malloc","_free"]' \
  -s EXPORTED_RUNTIME_METHODS='["HEAPU8","stringToUTF8","lengthBytesUTF8"]' \
  -o docs/tiny_gpt.js

cp model/sherlock.tgpt docs/sherlock.tgpt
ls -lh docs/tiny_gpt.js docs/tiny_gpt.wasm docs/sherlock.tgpt
