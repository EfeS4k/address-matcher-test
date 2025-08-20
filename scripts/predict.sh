#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

TEST_PATH="${TEST_PATH:-data/input/test.csv}"
GAZ_PATH="${GAZ_PATH:-data/input/turkiye_posta_kodlari.csv}"
MODEL_PATH="${MODEL_PATH:-models/linear_tfidf.joblib}"
SAMPLE_SUB="${SAMPLE_SUB:-data/input/sample_submission.csv}"
OUT_PATH="${OUT_PATH:-submissions/submission.csv}"

mkdir -p "$(dirname "$OUT_PATH")"

echo "[predict] test=$TEST_PATH"
echo "[predict] gaz=$GAZ_PATH"
echo "[predict] model=$MODEL_PATH"
echo "[predict] sample_sub=$SAMPLE_SUB"
echo "[predict] out=$OUT_PATH"

python -m addrmatch.pipeline.main predict \
  --test "$TEST_PATH" \
  --gaz "$GAZ_PATH" \
  --model "$MODEL_PATH" \
  --sample-sub "$SAMPLE_SUB" \
  --out "$OUT_PATH" \
  "$@"
