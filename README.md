# Turkish Address Matching / Resolution – Full Scaffold

This repository is ready for the hackathon. It implements:
- **Hierarchical resolution** using `turkiye_posta_kodlari.csv` → İl → İlçe → Semt/Bucak/Belde → Mahalle → PK
- **Text normalization** (abbreviations, punctuation, diacritics)
- **Feature extraction** (char & word TF‑IDF + gazetteer features)
- **Training & inference** to predict `label` for addresses
- **Submission writer** compatible with `sample_submission.csv`

## Expected input files (put these under `data/input/`)
- `turkiye_posta_kodlari.csv` (columns: il, ilçe, semt_bucak_belde, mahalle, PK)
- `train.csv` (columns: address, label)
- `test.csv` (columns: id, address)
- `sample_submission.csv` (columns: id, label)

> **Do NOT commit those 4 CSVs** — they are not included in this scaffold. Just place them into `data/input/`.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Train
python -m addrmatch.pipeline.main train   --train data/input/train.csv   --gaz data/input/turkiye_posta_kodlari.csv   --model-out models/linear_tfidf.joblib

# Predict
python -m addrmatch.pipeline.main predict   --test data/input/test.csv   --gaz data/input/turkiye_posta_kodlari.csv   --model models/linear_tfidf.joblib   --sample-sub data/input/sample_submission.csv   --out submissions/submission.csv
```

### Script runner
```bash
bash scripts/run_all.sh
```

## Project structure
```
address-matcher-full/
├── data/
│   ├── input/                     # ⬅️ place your 4 CSVs here
│   └── processed/                 # intermediate artifacts
├── models/                        # saved .joblib model(s)
├── submissions/                   # final CSVs for leaderboard
├── scripts/
│   └── run_all.sh                 # train + predict convenience
├── src/addrmatch/
│   ├── pipeline/main.py           # CLI (Typer)
│   ├── data/io.py                 # CSV readers
│   ├── data/gazetteer.py          # hierarchical resolver + duplicate ilçe handling
│   ├── features/text.py           # normalization & abbrev expansions
│   ├── features/ner.py            # (optional) NER features
│   ├── model/estimator.py         # sklearn TF‑IDF + OHE + linear classifier
│   ├── utils/log.py               # rich logging
│   └── __init__.py
├── tests/
│   └── test_smoke.py
├── requirements.txt
├── pyproject.toml                 # optional packaging
└── README.md
```

## Notes
- **Duplicate İlçe names**: the resolver restricts İlçe search by detected İl; if an İlçe is in the known duplicate list, it re-scores candidate **İl** among the duplicates using fuzzy matching on the full text.
- You can add NER features via `features/ner.py` (uses `akdeniz27/xlm-roberta-base-turkish-ner`). Not enabled by default; add them to the pipeline if desired.
- Tune F1 by adjusting TF‑IDF n-grams, classifier regularization, and adding more gazetteer constraints.
