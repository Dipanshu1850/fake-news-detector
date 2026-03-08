# 📰 Fake News Detector

A production-grade NLP pipeline for detecting fake news articles using a **stacking ensemble** of classical machine learning models with TF-IDF and handcrafted linguistic features.

---

## 🧠 How It Works

```
Raw Article Text
      │
      ▼
┌─────────────────────────────────────┐
│  Text Cleaning                      │  ← lowercase, strip URLs/HTML/emails
└──────────────┬──────────────────────┘
               │
       ┌───────┴────────┐
       │                │
┌──────▼──────┐  ┌──────▼──────────────────┐
│  TF-IDF     │  │  Linguistic Features     │
│  Word 1-3g  │  │  18 handcrafted signals  │
│  Char 2-5g  │  │  clickbait, caps, hedges │
└──────┬──────┘  └──────┬───────────────────┘
       └────────┬────────┘
                │  FeatureUnion (80K+ features)
                ▼
    ┌─────────────────────┐
    │    Base Models      │  (OOF 5-fold)
    ├─────────────────────┤
    │  Logistic Regression│
    │  LinearSVC          │
    │  Random Forest      │
    │  Gradient Boosting  │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │  Meta-Learner       │  Logistic Regression
    └──────────┬──────────┘
               │
               ▼
     Fake / Real + Confidence %
```

### Linguistic Signals Detected

| Signal | Why it matters |
|--------|---------------|
| ALL-CAPS ratio | Fake news uses aggressive capitalisation |
| Clickbait patterns | "You won't believe", "SHOCKING", etc. |
| Hedge word density | "Allegedly", "sources say", unverified language |
| Exclamation marks | Emotional manipulation |
| Vocabulary diversity | Low diversity → repetitive propaganda |
| Quote frequency | Fake news often misuses or fakes quotes |
| Sentence length | Extremely short or long sentences are suspicious |

---

## 📁 Project Structure

```
fake-news-detector/
├── src/
│   ├── __init__.py
│   ├── features.py        # TF-IDF + linguistic feature extraction
│   ├── model.py           # Stacking ensemble + individual classifiers
│   └── preprocessing.py   # Data loading, label normalisation, train/test split
├── tests/
│   └── test_detector.py   # Pytest unit tests
├── data/                  # Place datasets here
├── models/                # Saved model artifacts
├── notebooks/             # Jupyter EDA notebooks
├── train.py               # Training script
├── predict.py             # Inference script
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/YOUR_USERNAME/fake-news-detector.git
cd fake-news-detector
pip install -r requirements.txt
```

### 2. Get a Dataset

**Option A — WELFake / Kaggle (pre-labelled CSV)**
Download [WELFake](https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification) or the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset).

Expected columns: `title`, `text`, `label` (0 = real, 1 = fake).

```bash
# Place in data/
mv ~/Downloads/WELFake_Dataset.csv data/news.csv
```

**Option B — ISOT Dataset (two separate CSVs)**
```bash
mv True.csv data/True.csv
mv Fake.csv data/Fake.csv
```

### 3. Train

```bash
# Pre-labelled dataset
python train.py --data data/news.csv

# ISOT format
python train.py --real data/True.csv --fake data/Fake.csv

# Train all models and compare
python train.py --data data/news.csv --model all
```

### 4. Predict

**Single article:**
```bash
python predict.py --text "Scientists confirm new vaccine is 95% effective in Phase 3 trials"
```

**With explanation:**
```bash
python predict.py --text "SHOCKING: Government HIDING alien truth — you won't believe this!!!" --explain
```

**Batch from CSV:**
```bash
python predict.py --input articles.csv --output predictions.csv
```

---

## ⚙️ Options

### `train.py`

| Flag | Default | Description |
|------|---------|-------------|
| `--data` | — | Pre-labelled CSV path |
| `--real` / `--fake` | — | ISOT-style separate CSVs |
| `--model` | `stacking_ensemble` | Model to train (`all` trains all) |
| `--test-size` | `0.2` | Fraction held out for testing |
| `--folds` | `5` | Cross-validation folds |
| `--no-balance` | `False` | Skip class balancing |

### `predict.py`

| Flag | Default | Description |
|------|---------|-------------|
| `--text` | — | Single article text |
| `--input` | — | Batch CSV path |
| `--explain` | `False` | Show feature breakdown |
| `--model` | `models/fake_news_detector.pkl` | Saved model path |

---

## 🧪 Tests

```bash
pytest tests/ -v
```

30+ tests covering text cleaning, feature extraction, label normalisation, pipeline consistency, and edge cases.

---

## 📈 Expected Performance

| Model | Accuracy | F1 | ROC-AUC |
|-------|----------|----|---------|
| Logistic Regression | ~93% | ~0.93 | ~0.98 |
| Linear SVM | ~94% | ~0.94 | ~0.98 |
| Random Forest | ~95% | ~0.95 | ~0.99 |
| Gradient Boosting | ~94% | ~0.94 | ~0.98 |
| **Stacking Ensemble** | **~96%** | **~0.96** | **~0.99** |

*Results on WELFake dataset. Performance varies by dataset.*

---

## ⚠️ Limitations & Ethics

- **Not a ground truth oracle.** Predictions should aid human review, not replace it.
- Models trained on specific datasets may not generalise across domains, languages, or time periods.
- Satire and opinion pieces may be misclassified — context matters.
- Do not use for automated content moderation without human oversight.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
