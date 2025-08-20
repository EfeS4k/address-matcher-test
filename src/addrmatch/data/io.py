from __future__ import annotations
import pandas as pd

def read_train(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    addr_col = cols.get('address') or cols.get('text') or cols.get('raw_address')
    label_col = cols.get('label') or cols.get('y') or cols.get('target')
    if addr_col is None or label_col is None:
        raise ValueError("train.csv must contain columns 'address' and 'label'")
    df = df[[addr_col, label_col]].rename(columns={addr_col: 'address', label_col: 'label'})
    return df

def read_test(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    id_col = cols.get('id') or cols.get('row_id')
    addr_col = cols.get('address') or cols.get('text') or cols.get('raw_address')
    if id_col is None or addr_col is None:
        raise ValueError("test.csv must contain columns 'id' and 'address'")
    df = df[[id_col, addr_col]].rename(columns={id_col: 'id', addr_col: 'address'})
    return df

def read_sample_sub(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    id_col = cols.get('id') or cols.get('row_id')
    label_col = cols.get('label') or cols.get('target')
    if id_col is None or label_col is None:
        raise ValueError("sample_submission.csv must contain columns 'id' and 'label'")
    df = df[[id_col, label_col]].rename(columns={id_col: 'id', label_col: 'label'})
    return df
