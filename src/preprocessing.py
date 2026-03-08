"""
Data loading, preprocessing, and dataset utilities.
Supports the WELFake / ISOT / Kaggle fake-news CSV formats out of the box.
"""

import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

from src.features import infer_label_column, prepare_text_column


# ─────────────────────────────────────────────
# Label Normalisation
# ─────────────────────────────────────────────

FAKE_SYNONYMS = {
    "fake", "0", "false", "unreliable", "bias", "conspiracy",
    "satire", "clickbait", "junksci", "hate", "bs", "hoax",
}
REAL_SYNONYMS = {
    "real", "1", "true", "reliable", "legit", "legitimate",
    "mainstream", "credible", "factual",
}


def normalise_label(value) -> int:
    """Map any label string/int → 1 (fake) or 0 (real)."""
    s = str(value).strip().lower()
    if s in FAKE_SYNONYMS:
        return 1
    if s in REAL_SYNONYMS:
        return 0
    # numeric fallback: 1 → fake, 0 → real (common in WELFake)
    try:
        return int(float(s))
    except ValueError:
        raise ValueError(f"Cannot map label '{value}' to 0/1.")


# ─────────────────────────────────────────────
# Loaders
# ─────────────────────────────────────────────

def load_single(path: str, label: int) -> pd.DataFrame:
    """Load a CSV where all rows belong to one class (ISOT-style)."""
    df = pd.read_csv(path)
    df["label"] = label
    return df


def load_labelled(path: str) -> pd.DataFrame:
    """
    Load a pre-labelled CSV.
    Automatically detects the label column and normalises values.
    """
    df = pd.read_csv(path)
    label_col = infer_label_column(df)
    if label_col is None:
        raise ValueError(
            f"No label column found in {path}. "
            "Expected one of: label, fake, class, target, is_fake."
        )
    df["label"] = df[label_col].apply(normalise_label)
    return df


def load_isot(real_path: str, fake_path: str) -> pd.DataFrame:
    """Load the ISOT dataset (two separate CSVs for real and fake)."""
    real = load_single(real_path, label=0)
    fake = load_single(fake_path, label=1)
    return pd.concat([real, fake], ignore_index=True)


# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────

def preprocess(
    df: pd.DataFrame,
    test_size: float = 0.2,
    balance: bool = True,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Full preprocessing pipeline:
    1. Combine title + body → clean text
    2. Optionally balance classes via under-sampling
    3. Train / test split

    Returns
    -------
    X_train, X_test : pd.Series  (cleaned text strings)
    y_train, y_test : pd.Series  (int labels: 0=real, 1=fake)
    """
    df = df.copy()
    df["clean_text"] = prepare_text_column(df)
    df = df[df["clean_text"].str.len() > 20].reset_index(drop=True)

    X = df["clean_text"]
    y = df["label"].astype(int)

    if balance:
        df_bal = pd.DataFrame({"text": X, "label": y})
        n_min = df_bal["label"].value_counts().min()
        balanced = pd.concat([
            resample(df_bal[df_bal["label"] == c],
                     replace=False, n_samples=n_min, random_state=random_state)
            for c in df_bal["label"].unique()
        ])
        X = balanced["text"]
        y = balanced["label"]
        print(f"Balanced dataset: {n_min} samples per class ({2 * n_min} total)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"Train: {len(X_train)}  |  Test: {len(X_test)}")
    return X_train, X_test, y_train.values, y_test.values


# ─────────────────────────────────────────────
# Stats
# ─────────────────────────────────────────────

def dataset_stats(df: pd.DataFrame) -> None:
    """Print a quick summary of the dataset."""
    print("── Dataset Summary ──────────────────────────")
    print(f"  Total rows   : {len(df):,}")
    if "label" in df.columns:
        vc = df["label"].value_counts()
        for lbl, cnt in vc.items():
            name = "Fake" if lbl == 1 else "Real"
            print(f"  {name} ({lbl})     : {cnt:,} ({cnt / len(df) * 100:.1f}%)")
    print(f"  Columns      : {list(df.columns)}")
