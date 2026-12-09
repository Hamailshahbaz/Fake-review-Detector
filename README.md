# Category-Aware Fake Review Detection (English + Roman Urdu)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fake-review-detector-xai.streamlit.app)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/hamailshahbaz/fake-review-detector-models)

The system reads product reviews in **English** or **Roman Urdu** and, for each one, returns:
**category -> fakeness score (0-1) -> label (fake / genuine) -> short explanation.**

## How it works
1. **Stage 1 - Category model:** predicts the product category (food, electronics, ...) from the review text.
2. **Stage 2 - Fake-review model:** reads the text AND the predicted category and outputs a fakeness score.
3. **Explainer:** shows why - influential words (model weights or word removal), writing-style cues, and a short explanation written by a Groq LLM (optional) or a rule-based template.

## Quick start (no training needed)
Trained checkpoints (~2.86 GB across `en/` and `ur/`) are hosted on Hugging Face at
[`hamailshahbaz/fake-review-detector-models`](https://huggingface.co/hamailshahbaz/fake-review-detector-models), not in GitHub.
On the first request for a language, `src/pipeline.py` downloads only the needed model folders into `models/` (about 1.4 GB per language). To fit small hosts such as Streamlit Community Cloud (~2.7 GB RAM), only one language's models are kept in memory at a time (`runtime.max_loaded_languages` in `config.yaml`).

```bash
git clone https://github.com/Hamailshahbaz/Fake-review-Detector.git
cd Fake-review-Detector
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

## Retraining from scratch (optional)
Datasets are not all stored in GitHub. Put them in `data/raw/`, `data/processed/` and `data/synthetic/`, then run the steps in order:
```bash
python scripts/01_prepare_data.py     # clean + split -> data/processed/ (en_train/val/test.csv, english_clean.csv)
python scripts/02_train_category.py   # Stage 1
python scripts/03_train_fake.py       # Stage 2 (text-only AND category-aware)
python scripts/04_evaluate.py         # metrics, per-category, comparison & confusion matrices
python scripts/05_run_explanations.py # explanations for human evaluation
```

## Repo structure
```
fake-review-detector/
│
├── README.md                  # What the project is, how to install, how to run
├── requirements.txt           # All Python libraries (pinned versions)
├── .gitignore                 # Ignore large artifacts/data/models/.env/__pycache__ as configured
├── config.yaml                # Shared settings: seeds, paths, thresholds, model names
│
├── data/
│   ├── raw/                   # Original raw CSV datasets (e.g., deceptive-opinion.csv, fake reviews dataset.csv)
│   ├── processed/             # Cleaned data + final train/val/test CSVs (e.g., english_clean.csv, en_train.csv, en_val.csv, en_test.csv)
│   └── synthetic/             # Roman Urdu splits and synthetic data (e.g., ru_train.csv, ru_val.csv, ru_test.csv)
│
├── src/                       # All real code lives here (importable Python package)
│   ├── data/
│   │   ├── load.py            # Dataset loaders -> unified column format
│   │   ├── clean.py           # Text cleaning and preprocessing
│   │   └── split.py           # Stratified train/val/test splitting
│   │
│   ├── models/
│   │   ├── baseline.py        # Shared TF-IDF vectorizer & Logistic Regression helpers
│   │   ├── transformer.py     # Hugging Face transformer training & inference (text & pair inputs)
│   │   ├── category_model.py  # Stage 1: predict category & out-of-fold categories
│   │   └── fake_model.py      # Stage 2: text-only & category-aware fake-review scoring
│   │
│   ├── explain/
│   │   ├── model_evidence.py  # Word-level contributions for LR models (fake vs. genuine)
│   │   ├── linguistic_cues.py # Writing-style and structural cues
│   │   └── generate.py        # Combines evidence -> short readable explanation
│   │
│   ├── evaluate/
│   │   └── metrics.py         # Binary/per-category metrics, F1 threshold tuning, confusion
│   │
│   ├── pipeline.py            # End-to-end batch inference glue
│   └── utils.py               # Seeds, logging, config/split loading, path & JSON helpers
│
├── scripts/                   # Command-line entry points
│   ├── 01_prepare_data.py     # Clean and split raw review datasets
│   ├── 02_train_category.py   # Train Stage 1 product category classifier
│   ├── 03_train_fake.py       # Train Stage 2 fake-review detector (baseline & transformer)
│   ├── 04_evaluate.py         # Evaluate models and export metrics/predictions
│   ├── 05_run_explanations.py # Generate batch explanations and linguistic/model evidence
│   ├── 06_plot_comparisons.py # Generate evaluation comparison figures in results/figures/
│   └── roman_urdu.py          # Translate English splits into synthetic Roman Urdu via gpt-4o-mini
│
├── app/
│   └── streamlit_app.py       # Web UI: paste/upload reviews -> table with results
│
├── models/                    # Saved trained models, metadata, and SHAP background samples
│
└── results/
    ├── metrics/               # JSON/CSV scores, per-category F1, and test predictions
    └── figures/               # Confusion matrices and plots for the report

```

## Folder guide
| Folder | What lives there |
|---|---|
| `data/` | `raw/` source CSVs, `processed/` cleaned data and train/val/test splits, and `synthetic/`/Roman Urdu splits |
| `models/` | saved Stage 1 category models, Stage 2 baseline/transformer models, and explanation background samples |
| `src/data/` | loading, cleaning, Roman Urdu normalization, synthetic data, splits |
| `src/models/` | `baseline.py`, `transformer.py`, `category_model.py`, `fake_model.py` |
| `src/explain/`, `src/evaluate/`, `app/` | explanations, metrics, web UI |
| `src/pipeline.py` | glues everything together |
| `scripts/` | command-line steps, run in numbered order |