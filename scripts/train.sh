#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Varsayılan yollar (istiyorsan env ile override edebilirsin)
TRAIN_PATH="${TRAIN_PATH:-data/input/train.csv}"
GAZ_PATH="${GAZ_PATH:-data/input/turkiye_posta_kodlari.csv}"
MODEL_OUT="${MODEL_OUT:-models/linear_tfidf.joblib}"

mkdir -p "$(dirname "$MODEL_OUT")"

echo "[train] train=$TRAIN_PATH"
echo "[train] gaz=$GAZ_PATH"
echo "[train] model_out=$MODEL_OUT"

python -m addrmatch.pipeline.main train \
  --train "$TRAIN_PATH" \
  --gaz "$GAZ_PATH" \
  --model-out "$MODEL_OUT" \
  "$@"
