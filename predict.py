"""
predict.py — Run fake-news detection on new articles.

Usage
-----
    # Single article (from CLI)
    python predict.py --text "Scientists discover new treatment for cancer"

    # Batch from CSV
    python predict.py --input articles.csv --output predictions.csv

    # With explanation
    python predict.py --text "..." --explain
"""

import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import clean_text, LinguisticFeatureExtractor


CONFIDENCE_LABELS = {
    (0.0,  0.45): ("LIKELY REAL",   "🟢"),
    (0.45, 0.55): ("UNCERTAIN",     "🟡"),
    (0.55, 0.75): ("LIKELY FAKE",   "🟠"),
    (0.75, 1.01): ("LIKELY FAKE",   "🔴"),
}


def confidence_label(prob_fake: float):
    for (lo, hi), (label, icon) in CONFIDENCE_LABELS.items():
        if lo <= prob_fake < hi:
            return label, icon
    return "UNCERTAIN", "🟡"


def parse_args():
    parser = argparse.ArgumentParser(description="Fake News Detector — Inference")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text",  type=str, help="Single article text to classify")
    source.add_argument("--input", type=str, help="Path to CSV with articles")

    parser.add_argument("--model",   default="models/fake_news_detector.pkl")
    parser.add_argument("--output",  default="predictions.csv")
    parser.add_argument("--explain", action="store_true", help="Show linguistic feature breakdown")
    return parser.parse_args()


def load_model(path: str):
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["model"], bundle["feature_pipeline"], bundle.get("model_name", "model")


def explain(text: str) -> None:
    """Print linguistic features that may indicate fake news."""
    extractor = LinguisticFeatureExtractor()
    feats = extractor._extract(text)
    names = extractor.feature_names

    print("\n── Linguistic Feature Breakdown ──────────────")
    signals = []
    for name, val in zip(names, feats):
        if val > 0:
            signals.append((name, val))

    for name, val in sorted(signals, key=lambda x: -x[1])[:10]:
        bar = "█" * int(min(val, 20))
        print(f"  {name:<25} {val:>6.2f}  {bar}")

    # Specific warnings
    if feats[7] > 0.15:   print("  ⚠  High ALL-CAPS ratio")
    if feats[8] > 2:      print("  ⚠  Many exclamation marks")
    if feats[10] > 0:     print("  ⚠  Clickbait language detected")
    if feats[11] > 3:     print("  ⚠  Many hedge words (unconfirmed claims)")
    if feats[5] < 0.4:   print("  ⚠  Low vocabulary diversity")


def predict_single(text: str, model, feature_pipeline, show_explain: bool = False) -> dict:
    cleaned = clean_text(text)
    features = feature_pipeline.transform([cleaned])
    prob_fake = model.predict_proba(features)[0][1]
    label, icon = confidence_label(prob_fake)

    result = {
        "prediction": "FAKE" if prob_fake >= 0.5 else "REAL",
        "verdict": label,
        "confidence": f"{prob_fake * 100:.1f}% fake",
        "prob_fake": round(prob_fake, 4),
        "prob_real": round(1 - prob_fake, 4),
    }

    print(f"\n{'─'*50}")
    print(f"  {icon}  {label}")
    print(f"  Fake probability : {prob_fake * 100:.1f}%")
    print(f"  Real probability : {(1 - prob_fake) * 100:.1f}%")
    print(f"{'─'*50}")

    if show_explain:
        explain(text)

    return result


def main():
    args = parse_args()
    print(f"Loading model: {args.model}")
    model, feature_pipeline, model_name = load_model(args.model)
    print(f"Model: {model_name}")

    if args.text:
        print(f"\nAnalysing: \"{args.text[:100]}{'...' if len(args.text) > 100 else ''}\"")
        predict_single(args.text, model, feature_pipeline, show_explain=args.explain)

    else:
        df = pd.read_csv(args.input)
        text_cols = [c for c in df.columns if c.lower() in ("text", "body", "content", "article", "title")]
        if not text_cols:
            text_cols = [df.select_dtypes(include="object").columns[0]]

        print(f"Processing {len(df)} articles from column '{text_cols[0]}'...")
        texts = df[text_cols[0]].fillna("").apply(clean_text).tolist()
        features = feature_pipeline.transform(texts)
        probs = model.predict_proba(features)[:, 1]
        preds = (probs >= 0.5).astype(int)

        df["prediction"]  = ["FAKE" if p else "REAL" for p in preds]
        df["prob_fake"]   = np.round(probs, 4)
        df["prob_real"]   = np.round(1 - probs, 4)

        df.to_csv(args.output, index=False)
        print(f"Predictions saved → {args.output}")
        print(f"  FAKE: {preds.sum():,}  |  REAL: {(~preds.astype(bool)).sum():,}")


if __name__ == "__main__":
    main()
