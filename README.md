# Category-Aware Fake Review Detection (English + Roman Urdu)

The system reads a batch of reviews and, for each one, returns:
**category -> fakeness score (0-1) -> label (fake / genuine) -> short explanation.**

## How it works
1. **Stage 1 - Category model:** reads the review text and guesses the product category (food, electronics, ...).
2. **Stage 2 - Fake-review model:** reads the text AND the category and outputs a fakeness score.
3. **Explainer:** shows why (important words + simple writing-style red flags).

## Setup
```bash
git clone https://github.com/Hamailshahbaz/Fake-review-Detector.git
cd Fake-review-Detector
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                 # then put your own OpenAI key inside
```

## Get the data
Datasets are not all stored in GitHub.
```
data/raw/
data/processed/
data/synthetic/
```
Run `python scripts/01_prepare_data.py` to generate and split the processed CSVs in `data/processed/` (`en_train.csv`, `en_val.csv`, `en_test.csv`, and `english_clean.csv`).

## Run order
```bash
python scripts/01_prepare_data.py     # clean + split -> data/processed/
python scripts/02_train_category.py   # Stage 1
python scripts/03_train_fake.py       # Stage 2 (text-only AND category-aware)
python scripts/04_evaluate.py         # metrics, per-category, comparison & confusion matrices
python scripts/05_run_explanations.py # explanations for human evaluation
streamlit run app/streamlit_app.py    # demo UI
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
