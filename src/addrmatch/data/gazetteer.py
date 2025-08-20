from __future__ import annotations
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Dict, Any
from rapidfuzz import process, fuzz

# The 24 (actually 25 lines incl. multi-province) duplicate-named ilçes
DUPLICATE_DISTRICTS = {
    "Aksu": ["Antalya", "Isparta"],
    "Altınyayla": ["Burdur", "Sivas"],
    "Aydıncık": ["Mersin", "Yozgat"],
    "Ayvacık": ["Çanakkale", "Samsun"],
    "Bayat": ["Afyonkarahisar", "Çorum"],
    "Bozkurt": ["Denizli", "Kastamonu"],
    "Edremit": ["Balıkesir", "Van"],
    "Ereğli": ["Konya", "Zonguldak"],
    "Gölbaşı": ["Adıyaman", "Ankara"],
    "Gönen": ["Balıkesir", "Isparta"],
    "Güzelyurt": ["Aksaray", "Kıbrıs"],
    "Kale": ["Denizli", "Malatya"],
    "Kemalpaşa": ["Artvin", "İzmir"],
    "Kemer": ["Antalya", "Burdur"],
    "Köprübaşı": ["Manisa", "Trabzon"],
    "Ortaköy": ["Aksaray", "Çorum"],
    "Ovacık": ["Karabük", "Tunceli"],
    "Pazar": ["Rize", "Tokat"],
    "Pınarbaşı": ["Kastamonu", "Kayseri"],
    "Saray": ["Tekirdağ", "Van"],
    "Ulubey": ["Ordu", "Uşak"],
    "Yenice": ["Çanakkale", "Karabük"],
    "Yenipazar": ["Aydın", "Bilecik"],
    "Yenişehir": ["Bursa", "Diyarbakır", "Mersin"],
    "Yeşilyurt": ["Malatya", "Tokat"],
}

@dataclass
class Resolved:
    il: str = ""
    ilce: str = ""
    semt_bucak_belde: str = ""
    mahalle: str = ""
    pk: str = ""

class Gazetteer:
    def __init__(self, path: str):
        df = pd.read_csv(path)
        cols = {c.lower(): c for c in df.columns}
        self.col_il = cols.get('il') or cols.get('city') or 'il'
        self.col_ilce = cols.get('ilçe') or cols.get('ilce') or 'ilçe'
        self.col_semt = cols.get('semt_bucak_belde') or cols.get('semt') or 'semt_bucak_belde'
        self.col_mahalle = cols.get('mahalle') or 'mahalle'
        self.col_pk = cols.get('pk') or cols.get('posta_kodu') or 'PK'

        # Keep only necessary columns
        self.df = df[[self.col_il, self.col_ilce, self.col_semt, self.col_mahalle, self.col_pk]].fillna("")
        for c in [self.col_il, self.col_ilce, self.col_semt, self.col_mahalle]:
            self.df[c] = self.df[c].astype(str).str.strip()

        self.provinces = sorted(self.df[self.col_il].unique().tolist())
        self.by_province: Dict[str, pd.DataFrame] = {p: self.df[self.df[self.col_il] == p] for p in self.provinces}
        self.districts_by_province: Dict[str, list[str]] = {
            p: sorted(self.by_province[p][self.col_ilce].unique().tolist()) for p in self.provinces
        }

    def find_il(self, text: str, score_cutoff: int = 90) -> str:
        match = process.extractOne(text, self.provinces, scorer=fuzz.WRatio, score_cutoff=score_cutoff)
        return match[0] if match else ""

    def find_ilce(self, text: str, il: Optional[str] = None, score_cutoff: int = 88) -> str:
        if il and il in self.districts_by_province:
            candidates = self.districts_by_province[il]
        else:
            candidates = sorted(self.df[self.col_ilce].unique().tolist())
        match = process.extractOne(text, candidates, scorer=fuzz.WRatio, score_cutoff=score_cutoff)
        return match[0] if match else ""

    def find_semt(self, text: str, il: str, ilce: str, score_cutoff: int = 86) -> str:
        subset = self.df[(self.df[self.col_il] == il) & (self.df[self.col_ilce] == ilce)]
        candidates = sorted(subset[self.col_semt].unique().tolist())
        candidates = [c for c in candidates if c]
        if not candidates:
            return ""
        match = process.extractOne(text, candidates, scorer=fuzz.WRatio, score_cutoff=score_cutoff)
        return match[0] if match else ""

    def find_mahalle(self, text: str, il: str, ilce: str, semt: str, score_cutoff: int = 84) -> str:
        subset = self.df[(self.df[self.col_il] == il) & (self.df[self.col_ilce] == ilce)]
        if semt:
            subset = subset[subset[self.col_semt] == semt]
        candidates = sorted(subset[self.col_mahalle].unique().tolist())
        candidates = [c for c in candidates if c]
        if not candidates:
            return ""
        match = process.extractOne(text, candidates, scorer=fuzz.WRatio, score_cutoff=score_cutoff)
        return match[0] if match else ""

    def find_pk(self, il: str, ilce: str, semt: str, mahalle: str) -> str:
        sub = self.df[(self.df[self.col_il] == il) & (self.df[self.col_ilce] == ilce)]
        if semt:
            sub = sub[sub[self.col_semt] == semt]
        if mahalle:
            sub = sub[sub[self.col_mahalle] == mahalle]
        if len(sub) == 0:
            return ""
        return str(sub[self.col_pk].mode().iloc[0]) if not sub[self.col_pk].isna().all() else ""

    def resolve(self, text: str) -> Resolved:
        # Always try il first (unique), then narrow search spaces
        il = self.find_il(text) or ""
        ilce = self.find_ilce(text, il=il) if il else self.find_ilce(text)

        # If ilçe is in duplicate list and il doesn't match, try re-picking il among duplicates
        if ilce in DUPLICATE_DISTRICTS and il not in DUPLICATE_DISTRICTS[ilce]:
            candidates = DUPLICATE_DISTRICTS[ilce]
            m = process.extractOne(text, candidates, scorer=fuzz.WRatio)
            il = m[0] if m else il

        semt = self.find_semt(text, il=il, ilce=ilce) if il and ilce else ""
        mahalle = self.find_mahalle(text, il=il, ilce=ilce, semt=semt) if il and ilce else ""
        pk = self.find_pk(il, ilce, semt, mahalle) if il and ilce else ""
        return Resolved(il=il, ilce=ilce, semt_bucak_belde=semt, mahalle=mahalle, pk=pk)
