from __future__ import annotations
from typing import Dict, Any

try:
    from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
except Exception:
    AutoTokenizer = AutoModelForTokenClassification = pipeline = None

MODEL_ID = "akdeniz27/xlm-roberta-base-turkish-ner"

def load_ner(model_id: str = MODEL_ID):
    if AutoTokenizer is None:
        raise RuntimeError("transformers not installed. `pip install transformers torch`.")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForTokenClassification.from_pretrained(model_id)
    ner = pipeline("token-classification", model=model, tokenizer=tok, aggregation_strategy="simple")
    return ner

def ner_features(ner_pipe, text: str) -> Dict[str, Any]:
    ents = ner_pipe(text)
    feats = {}
    for e in ents:
        g = (e.get("entity_group") or e.get("entity") or "").upper()
        feats[f"ner_has_{g}"] = 1
        feats[f"ner_cnt_{g}"] = feats.get(f"ner_cnt_{g}", 0) + 1
    return feats
