"""
Unit tests for the fake news detector.
Run with: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest

from src.features import (
    LinguisticFeatureExtractor,
    clean_text,
    build_feature_pipeline,
    prepare_text_column,
)
from src.preprocessing import normalise_label, dataset_stats


# ─────────────────────────────────────────────
# Text Cleaning
# ─────────────────────────────────────────────

class TestCleanText:
    def test_lowercases(self):
        assert clean_text("HELLO WORLD") == "hello world"

    def test_removes_url(self):
        result = clean_text("Visit http://example.com for more")
        assert "http" not in result
        assert "example.com" not in result

    def test_removes_html(self):
        result = clean_text("<b>Breaking</b> news today")
        assert "<b>" not in result
        assert "breaking" in result

    def test_handles_empty(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_replaces_numbers(self):
        result = clean_text("There are 42 confirmed cases")
        assert "NUM" in result

    def test_strips_extra_whitespace(self):
        result = clean_text("too   many    spaces")
        assert "  " not in result


# ─────────────────────────────────────────────
# Linguistic Features
# ─────────────────────────────────────────────

class TestLinguisticFeatureExtractor:
    def setup_method(self):
        self.extractor = LinguisticFeatureExtractor()

    def test_output_shape(self):
        texts = ["This is a test article.", "Another article here."]
        result = self.extractor.transform(texts)
        assert result.shape == (2, 18)

    def test_empty_text(self):
        result = self.extractor.transform([""])
        assert result.shape == (1, 18)
        assert (result == 0).all()

    def test_caps_ratio_detection(self):
        caps_text  = "THIS IS TOTALLY FAKE NEWS YOU MUST BELIEVE IT"
        normal_text = "this is a normal article about science"
        r_caps   = self.extractor._extract(caps_text)
        r_normal = self.extractor._extract(normal_text)
        # caps_ratio is at index 7
        assert r_caps[7] > r_normal[7]

    def test_exclamation_count(self):
        text = "SHOCKING!!! You won't believe this!!!"
        feats = self.extractor._extract(text)
        assert feats[8] >= 6  # exclamation_count

    def test_clickbait_detection(self):
        clickbait = "You won't believe this shocking exclusive revelation!!!"
        normal    = "Scientists publish study on climate change"
        c_feats = self.extractor._extract(clickbait)
        n_feats = self.extractor._extract(normal)
        assert c_feats[10] > n_feats[10]  # clickbait_score

    def test_feature_names_length(self):
        assert len(self.extractor.feature_names) == 18

    def test_pandas_series_input(self):
        series = pd.Series(["Article one.", "Article two."])
        result = self.extractor.transform(series)
        assert result.shape == (2, 18)

    def test_idempotent(self):
        texts = ["Test article about politics."] * 5
        r1 = self.extractor.transform(texts)
        r2 = self.extractor.transform(texts)
        np.testing.assert_array_equal(r1, r2)


# ─────────────────────────────────────────────
# Feature Pipeline
# ─────────────────────────────────────────────

class TestFeaturePipeline:
    def test_fit_transform_shape(self):
        texts = [
            "Scientists discover a new cure for cancer in landmark study.",
            "SHOCKING: Government hides alien truth — you won't believe this!!!",
            "The stock market rose three percent yesterday amid trade talks.",
            "Deep state conspiracy revealed by anonymous whistleblower sources.",
        ]
        pipeline = build_feature_pipeline(max_features_word=500, max_features_char=200)
        X = pipeline.fit_transform(texts)
        assert X.shape[0] == 4
        assert X.shape[1] > 0

    def test_transform_consistency(self):
        texts_train = ["Normal news article about economy."] * 10
        texts_test  = ["Breaking news about politics today."] * 3
        pipeline = build_feature_pipeline(max_features_word=200, max_features_char=100)
        pipeline.fit(texts_train)
        X1 = pipeline.transform(texts_test)
        X2 = pipeline.transform(texts_test)
        np.testing.assert_array_almost_equal(X1.toarray(), X2.toarray())


# ─────────────────────────────────────────────
# Label Normalisation
# ─────────────────────────────────────────────

class TestNormaliseLabel:
    @pytest.mark.parametrize("raw,expected", [
        ("fake", 1), ("FAKE", 1), ("0", 1), ("false", 1), ("unreliable", 1),
        ("real", 0), ("REAL", 0), ("1", 0), ("true", 0), ("reliable", 0),
        (0, 1), (1, 0),
    ])
    def test_known_labels(self, raw, expected):
        assert normalise_label(raw) == expected

    def test_unknown_raises(self):
        with pytest.raises((ValueError, Exception)):
            normalise_label("unknown_label_xyz")


# ─────────────────────────────────────────────
# prepare_text_column
# ─────────────────────────────────────────────

class TestPrepareTextColumn:
    def test_combines_title_and_text(self):
        df = pd.DataFrame({
            "title": ["Breaking: Aliens Found"],
            "text":  ["Scientists confirm discovery on Mars."],
        })
        result = prepare_text_column(df)
        assert "aliens" in result.iloc[0].lower()
        assert "scientists" in result.iloc[0].lower()

    def test_handles_missing_values(self):
        df = pd.DataFrame({"text": [None, "Valid article here."]})
        result = prepare_text_column(df)
        assert result.iloc[0] == ""
        assert len(result.iloc[1]) > 0

    def test_returns_series(self):
        df = pd.DataFrame({"text": ["Article one.", "Article two."]})
        result = prepare_text_column(df)
        assert isinstance(result, pd.Series)
        assert len(result) == 2
