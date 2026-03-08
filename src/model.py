"""
Fake News Detector — Model Definitions
Multi-model ensemble with TF-IDF + handcrafted linguistic features.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# Stacking Ensemble
# ─────────────────────────────────────────────

class StackingClassifier(BaseEstimator, ClassifierMixin):
    """
    Two-layer stacking ensemble:
      Layer 1: LR, LinearSVC, RandomForest, GradientBoosting
      Layer 2: Logistic Regression meta-learner
    Uses stratified out-of-fold predictions to avoid leakage.
    """

    def __init__(self, n_folds: int = 5, random_state: int = 42):
        self.n_folds = n_folds
        self.random_state = random_state
        self.base_models_: list = []
        self.meta_model_: LogisticRegression = None
        self.classes_: np.ndarray = None

    def _base_model_configs(self):
        rs = self.random_state
        return [
            ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=rs)),
            ("svm", CalibratedClassifierCV(LinearSVC(C=0.5, max_iter=2000, random_state=rs))),
            ("rf",  RandomForestClassifier(n_estimators=300, max_depth=12,
                                           min_samples_leaf=5, random_state=rs, n_jobs=-1)),
            ("gb",  GradientBoostingClassifier(n_estimators=300, learning_rate=0.05,
                                               max_depth=4, random_state=rs)),
        ]

    def _oof_predictions(self, X, y):
        """Generate out-of-fold probability predictions for meta-learning."""
        n_models = len(self._base_model_configs())
        meta = np.zeros((X.shape[0], n_models))
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)

        for i, (_, model) in enumerate(self._base_model_configs()):
            for tr_idx, val_idx in skf.split(X, y):
                X_tr, X_val = X[tr_idx], X[val_idx]
                y_tr = y[tr_idx]
                clone = model.__class__(**model.get_params())
                clone.fit(X_tr, y_tr)
                meta[val_idx, i] = clone.predict_proba(X_val)[:, 1]

        return meta

    def fit(self, X, y):
        import scipy.sparse as sp
        if sp.issparse(X):
            X = X.toarray()
        X = np.array(X, dtype=np.float32)
        y = np.array(y)
        self.classes_ = np.unique(y)

        # OOF for meta-learner training
        meta_train = self._oof_predictions(X, y)

        # Fit base models on full data
        self.base_models_ = []
        for name, model in self._base_model_configs():
            m = model.__class__(**model.get_params())
            m.fit(X, y)
            self.base_models_.append((name, m))

        # Fit meta-learner
        self.meta_model_ = LogisticRegression(C=1.0, max_iter=1000, random_state=self.random_state)
        self.meta_model_.fit(meta_train, y)
        return self

    def _meta_features(self, X):
        import scipy.sparse as sp
        if sp.issparse(X):
            X = X.toarray()
        X = np.array(X, dtype=np.float32)
        return np.column_stack([m.predict_proba(X)[:, 1] for _, m in self.base_models_])

    def predict(self, X):
        return self.meta_model_.predict(self._meta_features(X))

    def predict_proba(self, X):
        return self.meta_model_.predict_proba(self._meta_features(X))


# ─────────────────────────────────────────────
# Individual Model Builders
# ─────────────────────────────────────────────

def build_models(random_state: int = 42) -> dict:
    """Return a dict of named sklearn-compatible classifiers."""
    return {
        "logistic_regression": LogisticRegression(C=1.0, max_iter=1000, random_state=random_state),
        "naive_bayes": MultinomialNB(alpha=0.1),
        "linear_svm": CalibratedClassifierCV(
            LinearSVC(C=0.5, max_iter=2000, random_state=random_state)
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=5,
            random_state=random_state, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, random_state=random_state
        ),
        "stacking_ensemble": StackingClassifier(n_folds=5, random_state=random_state),
    }


# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────

def evaluate(model, X_test, y_test, model_name: str = "Model") -> dict:
    """Compute accuracy, F1, ROC-AUC and print a classification report."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, average="weighted")
    roc    = roc_auc_score(y_test, y_prob)

    print(f"\n── {model_name} ────────────────────────────")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1       : {f1:.4f}")
    print(f"  ROC-AUC  : {roc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))

    return {"accuracy": round(acc, 4), "f1": round(f1, 4), "roc_auc": round(roc, 4)}


def cross_validate(model, X, y, n_folds: int = 5, random_state: int = 42) -> dict:
    """Run stratified k-fold CV and return mean ± std for accuracy & F1."""
    import scipy.sparse as sp
    if sp.issparse(X):
        X = X.toarray()

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    acc_scores = cross_val_score(model, X, y, cv=skf, scoring="accuracy", n_jobs=-1)
    f1_scores  = cross_val_score(model, X, y, cv=skf, scoring="f1_weighted", n_jobs=-1)

    return {
        "cv_accuracy": round(acc_scores.mean(), 4),
        "cv_accuracy_std": round(acc_scores.std(), 4),
        "cv_f1": round(f1_scores.mean(), 4),
        "cv_f1_std": round(f1_scores.std(), 4),
    }
