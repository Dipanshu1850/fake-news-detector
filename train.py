"""
train.py — Train and evaluate the fake news detector.

Usage
-----
    # Pre-labelled dataset (WELFake / Kaggle)
    python train.py --data data/news.csv

    # ISOT-style (separate real/fake files)
    python train.py --real data/True.csv --fake data/Fake.csv

    # Extra options
    python train.py --data data/news.csv --model stacking_ensemble --folds 5
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import build_feature_pipeline
from src.model import build_models, cross_validate, evaluate
from src.preprocessing import dataset_stats, load_isot, load_labelled, preprocess


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Fake News Detector — Training")
    data_group = parser.add_mutually_exclusive_group(required=True)
    data_group.add_argument("--data",              help="Path to pre-labelled CSV")
    data_group.add_argument("--real",              help="Path to real-news CSV (ISOT format)")

    parser.add_argument("--fake",                  help="Path to fake-news CSV (ISOT format)")
    parser.add_argument("--model", default="stacking_ensemble",
                        choices=["logistic_regression", "naive_bayes", "linear_svm",
                                 "random_forest", "gradient_boosting", "stacking_ensemble", "all"],
                        help="Which model(s) to train")
    parser.add_argument("--output-dir", default="models",  help="Directory to save artifacts")
    parser.add_argument("--test-size",  type=float, default=0.2)
    parser.add_argument("--folds",      type=int,   default=5)
    parser.add_argument("--seed",       type=int,   default=42)
    parser.add_argument("--no-balance", action="store_true", help="Skip class balancing")
    return parser.parse_args()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────
    if args.data:
        print(f"Loading: {args.data}")
        df = load_labelled(args.data)
    else:
        if not args.fake:
            raise ValueError("--fake is required when using --real (ISOT format)")
        print(f"Loading ISOT: {args.real} + {args.fake}")
        df = load_isot(args.real, args.fake)

    dataset_stats(df)

    # ── Preprocess ────────────────────────────
    X_train, X_test, y_train, y_test = preprocess(
        df,
        test_size=args.test_size,
        balance=not args.no_balance,
        random_state=args.seed,
    )

    # ── Featurise ─────────────────────────────
    print("\n── Building Features ─────────────────────────")
    feature_pipeline = build_feature_pipeline()
    X_train_feat = feature_pipeline.fit_transform(X_train.tolist())
    X_test_feat  = feature_pipeline.transform(X_test.tolist())
    print(f"  Feature matrix: {X_train_feat.shape}")

    # ── Select models ─────────────────────────
    all_models = build_models(random_state=args.seed)
    if args.model == "all":
        selected = all_models
    else:
        selected = {args.model: all_models[args.model]}

    # ── Train & evaluate ──────────────────────
    results = {}
    for name, model in selected.items():
        print(f"\n── Training: {name} ──────────────────────────")
        model.fit(X_train_feat, y_train)

        print(f"  Running {args.folds}-fold CV...")
        cv_metrics = cross_validate(model, X_train_feat, y_train,
                                    n_folds=args.folds, random_state=args.seed)

        test_metrics = evaluate(model, X_test_feat, y_test, model_name=name)
        results[name] = {**cv_metrics, **test_metrics}

    # ── Save best model ───────────────────────
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = selected[best_name]
    print(f"\n✓ Best model: {best_name}  (ROC-AUC = {results[best_name]['roc_auc']})")

    bundle = {
        "model": best_model,
        "feature_pipeline": feature_pipeline,
        "model_name": best_name,
    }
    model_path = output_dir / "fake_news_detector.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"  Model saved → {model_path}")

    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Results    → {results_path}")
    print("\n✓ Done.\n")


if __name__ == "__main__":
    main()
