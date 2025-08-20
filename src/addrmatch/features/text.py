from __future__ import annotations
import regex as re
from unidecode import unidecode
from tqdm.auto import tqdm
import pandas as pd

SPACE = re.compile(r"\s+")
ABBR = [
    ("Cd.", "Caddesi"), ("Cad.", "Caddesi"), ("Cadd.", "Caddesi"), ("Cadd", "Caddesi"),
    ("Sk.", "Sokak"), ("Sok.", "Sokak"),
    ("Blv.", "Bulvarı"), ("Bulv.", "Bulvarı"), ("Bul.", "Bulvarı"),
    ("Mh.", "Mahalle"), ("Mah.", "Mahalle"), ("Mahall.", "Mahalle"),
    ("Apt.", "Apartmanı"), ("Ap.", "Apartmanı"),
    ("Sit.", "Sitesi"), ("St.", "Sitesi"),
    ("No", "No:"), ("No:", "No:"),
    ("D.", "Daire"), ("Blk.", "Blok"),
]

def expand_abbrev(text: str) -> str:
    t = text
    for pat, rep in ABBR:
        t = re.sub(rf"(?i)\b{re.escape(pat)}\b", rep, t)
    t = re.sub(r"(?i)\bNo\b\s*:?", "No:", t)
    t = re.sub(r"\s*,\s*", ", ", t)
    t = re.sub(r"\s*:\s*", ": ", t)
    t = SPACE.sub(" ", t).strip()
    return t

def normalize(text: str) -> dict:
    t = expand_abbrev(text)
    t = re.sub(r"\s+", " ", t).strip()
    return {"norm": t, "ascii": unidecode(t)}

def normalize_series(series: pd.Series) -> pd.DataFrame:
    tqdm.pandas(desc="Normalizing addresses")
    return series.progress_apply(lambda x: normalize(x))