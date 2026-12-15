#!/bin/bash
# Скачивает исходный ONNX-файл с Hugging Face (зафиксированная ревизия),
# сверяет контрольную сумму и готовит model/model_fixed.onnx.
# Нужен только curl и установленный пакет onnx.
set -euo pipefail

MODEL_REPO="${MODEL_REPO:-chriamue/bird-species-classifier}"
MODEL_REVISION="${MODEL_REVISION:-c8b211833491b1032250462c2b7e53e02f4de336}"
MODEL_SHA256="${MODEL_SHA256:-09b950b371030de9003824baa66457f2e8fc4f96fe87a34cc4c3b242b2864d8b}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/model/onnx"
TARGET="$ROOT/model/onnx/model.onnx"

if ! echo "$MODEL_SHA256  $TARGET" | sha256sum --check --status 2>/dev/null; then
  curl --fail --location --silent --show-error \
    "https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REVISION/onnx/model.onnx" --output "$TARGET"
  echo "$MODEL_SHA256  $TARGET" | sha256sum --check
fi
python "$ROOT/scripts/prepare_model.py"
