"""
Feature extraction for fake news detection.
Combines TF-IDF bag-of-words with handcrafted linguistic signals.
"""

import re
import string
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler


# ─────────────────────────────────────────────
# Text Cleaning
# ─────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Normalize raw article text:
    - Lowercase
    - Remove URLs, HTML tags, email addresses
    - Strip punctuation & extra whitespace
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)          # URLs
    text = re.sub(r"<[^>]+>", " ", text)                   # HTML tags
    text = re.sub(r"\S+@\S+", " ", text)                   # emails
    text = re.sub(r"\d+", " NUM ", text)                   # numbers → token
    text = re.sub(r"[^\w\s]", " ", text)                   # punctuation
    text = re.sub(r"\s+", " ", text).strip()               # whitespace
    return text


def clean_series(series: pd.Series) -> pd.Series:
    return series.fillna("").apply(clean_text)


# ─────────────────────────────────────────────
# Linguistic Feature Extractor
# ─────────────────────────────────────────────

CLICKBAIT_PATTERNS = [
    r"\byou won'?t believe\b",
    r"\bshocking\b", r"\bbreaking\b", r"\burgent\b",
    r"\bexclusive\b", r"\bmust[ -]?read\b",
    r"\bthey don'?t want you to know\b",
    r"\bthe truth about\b",
    r"\bwhat (they|the media) (won'?t|didn'?t|refuses to) tell\b",
    r"[!]{2,}",                                 # multiple exclamation marks
    r"\ball caps\b",
]

HEDGE_WORDS = {
    "allegedly", "reportedly", "sources say", "unconfirmed", "rumored",
    "it is believed", "some claim", "many say", "experts suggest",
    "could", "may", "might", "possibly", "perhaps",
}


class LinguisticFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts 18 handcrafted linguistic features per article:

    Text statistics:
        word_count, char_count, avg_word_len, sentence_count,
        avg_sentence_len, unique_word_ratio, punctuation_ratio

    Credibility signals:
        caps_ratio, exclamation_count, question_count,
        clickbait_score, hedge_word_count, quote_count,
        numeric_count, ellipsis_count

    Title-body relationship (if title provided):
        title_word_count, title_caps_ratio, title_exclamation
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        if isinstance(X, pd.Series):
            texts = X.tolist()
        elif isinstance(X, np.ndarray):
            texts = X.tolist()
        else:
            texts = list(X)
        return np.array([self._extract(t) for t in texts], dtype=np.float32)

    def _extract(self, text: str) -> List[float]:
        if not isinstance(text, str) or not text.strip():
            return [0.0] * 18

        words     = text.split()
        sentences = re.split(r"[.!?]+", text)
        sentences = [s for s in sentences if s.strip()]
        chars     = len(text)

        word_count       = len(words)
        char_count       = chars
        avg_word_len     = np.mean([len(w) for w in words]) if words else 0
        sentence_count   = len(sentences)
        avg_sentence_len = word_count / max(sentence_count, 1)
        unique_word_ratio= len(set(w.lower() for w in words)) / max(word_count, 1)
        punct_count      = sum(1 for c in text if c in string.punctuation)
        punctuation_ratio= punct_count / max(chars, 1)

        caps_words       = sum(1 for w in words if w.isupper() and len(w) > 1)
        caps_ratio       = caps_words / max(word_count, 1)
        exclamation_count= text.count("!")
        question_count   = text.count("?")

        text_lower = text.lower()
        clickbait_score  = sum(
            1 for p in CLICKBAIT_PATTERNS if re.search(p, text_lower)
        )
        hedge_count      = sum(1 for h in HEDGE_WORDS if h in text_lower)
        quote_count      = text.count('"') + text.count("'") // 2
        numeric_count    = len(re.findall(r"\d+", text))
        ellipsis_count   = text.count("...") + text.count("…")

        # Title proxies (first sentence / first 10 words)
        title_approx     = " ".join(words[:10])
        title_wc         = min(word_count, 10)
        title_caps       = sum(1 for w in title_approx.split() if w.isupper() and len(w) > 1)
        title_caps_ratio = title_caps / max(title_wc, 1)
        title_excl       = title_approx.count("!")

        return [
            word_count, char_count, avg_word_len, sentence_count,
            avg_sentence_len, unique_word_ratio, punctuation_ratio,
            caps_ratio, exclamation_count, question_count,
            clickbait_score, hedge_count, quote_count,
            numeric_count, ellipsis_count,
            title_wc, title_caps_ratio, title_excl,
        ]

    @property
    def feature_names(self) -> List[str]:
        return [
            "word_count", "char_count", "avg_word_len", "sentence_count",
            "avg_sentence_len", "unique_word_ratio", "punctuation_ratio",
            "caps_ratio", "exclamation_count", "question_count",
            "clickbait_score", "hedge_word_count", "quote_count",
            "numeric_count", "ellipsis_count",
            "title_word_count", "title_caps_ratio", "title_exclamation",
        ]


# ─────────────────────────────────────────────
# TF-IDF Extractor (wrapper for FeatureUnion)
# ─────────────────────────────────────────────

class TextSelector(BaseEstimator, TransformerMixin):
    """Extract a single column from a DataFrame as a list of strings."""

    def __init__(self, column: str = "text"):
        self.column = column

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.column].fillna("").tolist()
        return [str(x) for x in X]


# ─────────────────────────────────────────────
# Full Feature Pipeline Builder
# ─────────────────────────────────────────────

def build_feature_pipeline(
    max_features_word: int = 50_000,
    max_features_char: int = 30_000,
    ngram_word: Tuple[int, int] = (1, 3),
    ngram_char: Tuple[int, int] = (2, 5),
) -> Pipeline:
    """
    Builds a feature pipeline combining:
    1. Word-level TF-IDF (unigrams to trigrams)
    2. Character-level TF-IDF (2–5 grams) — catches misspellings & style
    3. Linguistic handcrafted features

    Returns a sklearn Pipeline that accepts raw (cleaned) text strings.
    """
    word_tfidf = TfidfVectorizer(
        max_features=max_features_word,
        ngram_range=ngram_word,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"\b[a-z]{2,}\b",
        min_df=2,
        max_df=0.95,
    )

    char_tfidf = TfidfVectorizer(
        max_features=max_features_char,
        ngram_range=ngram_char,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="char_wb",
        min_df=3,
        max_df=0.95,
    )

    class DenseTransformer(BaseEstimator, TransformerMixin):
        """Convert sparse matrix to dense for FeatureUnion compatibility."""
        def fit(self, X, y=None): return self
        def transform(self, X):
            if sp.issparse(X): return X.toarray()
            return np.array(X)

    class ScaledLinguistic(BaseEstimator, TransformerMixin):
        def __init__(self):
            self.extractor = LinguisticFeatureExtractor()
            self.scaler = StandardScaler()
        def fit(self, X, y=None):
            features = self.extractor.transform(X)
            self.scaler.fit(features)
            return self
        def transform(self, X):
            features = self.extractor.transform(X)
            return self.scaler.transform(features)

    pipeline = Pipeline([
        ("features", FeatureUnion([
            ("word_tfidf", word_tfidf),
            ("char_tfidf", char_tfidf),
            ("linguistic", ScaledLinguistic()),
        ])),
    ])

    return pipeline


# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────

def prepare_text_column(df: pd.DataFrame) -> pd.Series:
    """
    Combine title + text columns (if available) into a single cleaned column.
    Handles common column name variants.
    """
    title_cols = [c for c in df.columns if c.lower() in ("title", "headline", "subject")]
    text_cols  = [c for c in df.columns if c.lower() in ("text", "body", "content", "article")]

    parts = []
    for col in title_cols[:1]:
        parts.append(df[col].fillna(""))
    for col in text_cols[:1]:
        parts.append(df[col].fillna(""))

    if not parts:
        # Fallback: use first string column
        str_cols = df.select_dtypes(include="object").columns.tolist()
        if str_cols:
            parts.append(df[str_cols[0]].fillna(""))

    combined = parts[0]
    for p in parts[1:]:
        combined = combined + " " + p

    return clean_series(combined)


def infer_label_column(df: pd.DataFrame) -> Optional[str]:
    """Find the label column automatically."""
    candidates = ["label", "fake", "class", "target", "is_fake", "real_or_fake"]
    for col in df.columns:
        if col.lower() in candidates:
            return col
    return None
