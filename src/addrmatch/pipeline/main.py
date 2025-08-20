from __future__ import annotations

# Intel/oneDAL hızlandırma (opsiyonel)
try:
    from sklearnex import patch_sklearn
    patch_sklearn()
except Exception:
    pass

import typer
from pathlib import Path
from typing import Dict, Any
from rich import print
from rich.table import Table
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from time import perf_counter

from ..utils.log import get_logger
from ..data.io import read_train, read_test, read_sample_sub
from ..data.gazetteer import Gazetteer
from ..features.text import normalize
from ..model.estimator import fit_and_eval, save_model, load_model

app = typer.Typer(add_completion=False)
log = get_logger(__name__)


def resolve_components(gaz: Gazetteer, text: str) -> Dict[str, Any]:
    res = gaz.resolve(text)
    return {
        "il": res.il,
        "ilce": res.ilce,
        "semt_bucak_belde": res.semt_bucak_belde,
        "mahalle": res.mahalle,
        "pk": res.pk,
    }


def preprocess_frame(df: pd.DataFrame, gaz: Gazetteer) -> pd.DataFrame:
    if "address" not in df.columns:
        raise ValueError("Expected 'address' column in the dataframe")

    # Normalize addresses with progress bar
    tqdm.pandas(desc="Normalizing addresses")
    norm = df["address"].progress_apply(normalize)

    df = df.copy()
    df["norm_text"] = [d["norm"] for d in norm]
    df["ascii_text"] = [d["ascii"] for d in norm]

    # Gazetteer resolution with progress bar
    tqdm.pandas(desc="Resolving components")
    comps = df["norm_text"].progress_apply(lambda t: resolve_components(gaz, t))

    df["il"] = comps.apply(lambda d: d["il"])
    df["ilce"] = comps.apply(lambda d: d["ilce"])
    df["semt_bucak_belde"] = comps.apply(lambda d: d["semt_bucak_belde"])
    df["mahalle"] = comps.apply(lambda d: d["mahalle"])
    df["pk"] = comps.apply(lambda d: d["pk"])
    return df


@app.command()
def train(
    train: Path = typer.Option(..., help="Path to data/input/train.csv"),
    gaz: Path = typer.Option(..., help="Path to data/input/turkiye_posta_kodlari.csv"),
    model_out: Path = typer.Option(
        ..., help="Path to save model, e.g., models/linear_tfidf.joblib"
    ),
    no_val: bool = typer.Option(False, help="Train on full data without validation split"),
    val_size: float = typer.Option(0.05, help="Validation fraction (0-1) if not --no_val"),
    seed: int = typer.Option(42, help="Random seed"),
):
    t0 = perf_counter()
    tqdm.write("[1/4] Loading data...")
    gazetteer = Gazetteer(str(gaz))
    df = read_train(str(train))

    tqdm.write("[2/4] Preprocessing...")
    df = preprocess_frame(df, gazetteer)

    tqdm.write("[3/4] Splitting data...")
    if not no_val:
        tr, va = train_test_split(
            df, test_size=val_size, random_state=seed, stratify=df["label"]
        )
    else:
        tr, va = df, df.sample(0, random_state=seed)

    tqdm.write("[4/4] Training model...")
    model, metrics = fit_and_eval(tr, va if len(va) else tr)
    save_model(model, str(model_out))

    print(f"[bold green]Saved model[/bold green]: {model_out}")
    if metrics:
        table = Table(title="Validation Metrics")
        table.add_column("Metric")
        table.add_column("Value")
        for k, v in metrics.items():
            table.add_row(k, f"{v:.4f}")
        print(table)

    tqdm.write(f"✅ Training finished in {perf_counter()-t0:.1f}s")


@app.command()
def predict(
    test: Path = typer.Option(..., help="Path to data/input/test.csv"),
    gaz: Path = typer.Option(..., help="Path to data/input/turkiye_posta_kodlari.csv"),
    model: Path = typer.Option(..., help="Path to trained model .joblib"),
    sample_sub: Path = typer.Option(..., help="Path to data/input/sample_submission.csv"),
    out: Path = typer.Option(..., help="Output path, e.g., submissions/submission.csv"),
):
    t0 = perf_counter()
    tqdm.write("[1/3] Loading data...")
    gazetteer = Gazetteer(str(gaz))
    df = read_test(str(test))

    tqdm.write("[2/3] Preprocessing...")
    dfp = preprocess_frame(df, gazetteer)

    tqdm.write("[3/3] Predicting...")
    clf = load_model(str(model))
    preds = clf.predict(dfp)

    sub = read_sample_sub(str(sample_sub)).copy()
    sub = sub.drop(columns=["label"]).merge(df[["id"]], on="id", how="right")
    sub["label"] = preds

    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"[bold green]Wrote submission[/bold green]: {out}")
    tqdm.write(f"✅ Prediction finished in {perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    app()
