#!/usr/bin/env bash
set -euo pipefail

python -m addrmatch.pipeline.main train   --train data/input/train.csv   --gaz data/input/turkiye_posta_kodlari.csv   --model-out models/linear_tfidf.joblib

python -m addrmatch.pipeline.main predict   --test data/input/test.csv   --gaz data/input/turkiye_posta_kodlari.csv   --model models/linear_tfidf.joblib   --sample-sub data/input/sample_submission.csv   --out submissions/submission.csv
