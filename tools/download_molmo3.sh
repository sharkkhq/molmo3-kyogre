#!/usr/bin/env bash
set -euo pipefail
DEST="${1:-models/molmo3-8b-raw}"
BASE="https://huggingface.co/allenai/Molmo3-8B/resolve/main"
mkdir -p "$DEST"

FILES=(
  config.json
  generation_config.json
  processor_config.json
  tokenizer_config.json
  tokenizer.json
  model.safetensors.index.json
  model-00001-of-00008.safetensors
  model-00002-of-00008.safetensors
  model-00003-of-00008.safetensors
  model-00004-of-00008.safetensors
  model-00005-of-00008.safetensors
  model-00006-of-00008.safetensors
  model-00007-of-00008.safetensors
  model-00008-of-00008.safetensors
)

for f in "${FILES[@]}"; do
  echo "==> Downloading $f"
  curl -fL -C - --retry 5 --retry-delay 2 "$BASE/$f" -o "$DEST/$f"
done
echo "Done: all Molmo3-8B files downloaded to $DEST"
