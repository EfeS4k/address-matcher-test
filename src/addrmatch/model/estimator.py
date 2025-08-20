from __future__ import annotations
from typing import Tuple, Dict, Any
import os
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from joblib import dump, load
from tqdm.auto import tqdm

tqdm.pandas()

# ---- Çevre değişkenleri ile ayarlar ----
AM_CHAR_MAX   = int(os.getenv("AM_CHAR_MAX",   "100000"))   # char n-gram üst sınırı
AM_WORD_MAX   = int(os.getenv("AM_WORD_MAX",   "50000"))    # word n-gram üst sınırı
AM_MIN_DF     = int(os.getenv("AM_MIN_DF",     "5"))        # TF-IDF min_df
AM_BATCH_SIZE = int(os.getenv("AM_BATCH_SIZE", "10000"))    # her 10k kayıtta bir log
AM_EPOCHS     = int(os.getenv("AM_EPOCHS",     "1"))        # epoch sayısı
AM_SHUFFLE    = int(os.getenv("AM_SHUFFLE",    "1"))        # 1: shuffle, 0: kapalı


def _make_ohe() -> OneHotEncoder:
    """scikit-learn sürümüne göre OneHotEncoder'ı doğru kur."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True, dtype=np.float32)


def _build_features() -> ColumnTransformer:
    # RAM için float32, pratik performans için sublinear_tf
    text_char = TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5),
        min_df=AM_MIN_DF, max_features=AM_CHAR_MAX,
        dtype=np.float32, sublinear_tf=True,
    )
    text_word = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2),
        min_df=AM_MIN_DF, max_features=AM_WORD_MAX,
        dtype=np.float32, sublinear_tf=True,
    )
    cat_ohe = _make_ohe()

    return ColumnTransformer(
        [
            ("char", text_char, "norm_text"),
            ("word", text_word, "norm_text"),
            ("cat",  cat_ohe,  ["il", "ilce", "semt_bucak_belde", "mahalle", "pk"]),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def _build_classifier() -> SGDClassifier:
    # partial_fit kullanacağımız için 'balanced' otomatiği YOK; ağırlıkları sample_weight ile geçeceğiz
    return SGDClassifier(
        loss="log_loss",
        alpha=1e-4,
        penalty="l2",
        # class_weight=None  # <-- ÖNEMLİ: 'balanced' kullanmıyoruz
        max_iter=1,       # her çağrıda tek geçiş; epoch döngüsünü biz yapıyoruz
        tol=None,
        average=True,
        random_state=42,
    )


def build_pipeline() -> Pipeline:
    """Tahminde kullanılacak (fit sonrası) Pipeline iskeleti."""
    features = _build_features()
    clf = _build_classifier()
    return Pipeline([("features", features), ("clf", clf)])


def _fit_features(features: ColumnTransformer, df: pd.DataFrame) -> ColumnTransformer:
    tqdm.write("[features] Fitting vectorizers & encoders...")
    features.fit(df)  # vocabulary + OHE kategorileri burada öğrenilir
    tqdm.write("[features] Done.")
    return features


def _partial_fit_classifier(
    clf: SGDClassifier,
    features: ColumnTransformer,
    train_df: pd.DataFrame,
    classes: np.ndarray,
) -> SGDClassifier:
    n = len(train_df)

    # ---- Sınıf ağırlıklarını bir kez hesapla (balanced eşdeğeri) ----
    class_weights_arr = compute_class_weight(
        class_weight="balanced", classes=classes, y=train_df["label"].to_numpy()
    )
    cw = {c: w for c, w in zip(classes, class_weights_arr)}

    for epoch in range(AM_EPOCHS):
        # Deterministik shuffle (isteğe bağlı)
        if AM_SHUFFLE:
            train_df = train_df.sample(frac=1.0, random_state=42 + epoch).reset_index(drop=True)

        tqdm.write(f"[train] Epoch {epoch+1}/{AM_EPOCHS} started.")
        for start in tqdm(range(0, n, AM_BATCH_SIZE),
                          desc=f"partial_fit (epoch {epoch+1})",
                          unit="batch"):
            end = min(start + AM_BATCH_SIZE, n)
            batch = train_df.iloc[start:end]

            # Dönüştür ve hedefi al
            Xb = features.transform(batch)
            yb = batch["label"].to_numpy()

            # Bu batch için örnek ağırlıkları: sınıf ağırlığını numuneye yansıt
            sw = np.array([cw[y_i] for y_i in yb], dtype=np.float32)

            if epoch == 0 and start == 0:
                clf.partial_fit(Xb, yb, classes=classes, sample_weight=sw)
            else:
                clf.partial_fit(Xb, yb, sample_weight=sw)

            tqdm.write(f"[train] processed {end:,}/{n:,} rows (epoch {epoch+1}/{AM_EPOCHS})")

        tqdm.write(f"[train] Epoch {epoch+1}/{AM_EPOCHS} finished.")
    return clf


def fit_and_eval(train_df: pd.DataFrame, val_df: pd.DataFrame) -> Tuple[Pipeline, Dict[str, Any]]:
    # 1) Özellikleri hazırla + fit et
    features = _build_features()
    features = _fit_features(features, train_df)

    # 2) Sınıfları hazırla ve sınıflandırıcıyı batch'lerle eğit
    classes = np.unique(train_df["label"].to_numpy())
    clf = _build_classifier()
    clf = _partial_fit_classifier(clf, features, train_df, classes)

    # 3) Değerlendirme
    tqdm.write("[eval] Predicting on validation set...")
    X_val = features.transform(val_df)
    y_val = val_df["label"].to_numpy()
    preds = clf.predict(X_val)
    f1 = f1_score(y_val, preds, average="macro")
    tqdm.write("[eval] Done.")

    # 4) Tahminde kolay kullanım için fitlenmiş objeleri Pipeline'da birleştir
    pipe = Pipeline([("features", features), ("clf", clf)])
    return pipe, {"val_macro_f1": f1}


def save_model(pipe: Pipeline, path: str):
    dump(pipe, path)


def load_model(path: str) -> Pipeline:
    return load(path)
