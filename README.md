# Category-Aware Fake Review Detection (English + Roman Urdu)

The system reads a batch of reviews and, for each one, returns:
**category -> fakeness score (0-1) -> label (fake / genuine) -> short explanation.**

## How it works
1. **Stage 1 - Category model:** reads the review text and guesses the product category (food, electronics, ...).
2. **Stage 2 - Fake-review model:** reads the text AND the category and outputs a fakeness score.
3. **Explainer:** shows why (important words + simple writing-style red flags).
Read `docs/FLOW.md` for the full, easy explanation.

## Setup
```bash
git clone https://github.com/Hamailshahbaz/Fake-review-Detector.git
cd Fake-review-Detector
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                 # then put your own OpenAI key inside
```

## Get the data
Datasets are NOT in GitHub. Download from the shared Drive folder (or the links in the proposal)
and place them like this:
```
data/raw/salminen/        data/raw/opspam/
data/raw/uci_roman_urdu/  data/raw/ruwv_nsr/
```

## Run order
```bash
python scripts/01_prepare_data.py     # clean + split -> data/processed/
python scripts/02_train_category.py   # Stage 1
python scripts/03_train_fake.py       # Stage 2 (text-only AND category-aware)
python scripts/04_evaluate.py         # metrics, per-category, cross-lingual
python scripts/05_run_explanations.py # explanations for human evaluation
streamlit run app/streamlit_app.py    # demo UI
```

## Repo structure
```
fake-review-detector/
│
├── README.md                  # What the project is, how to install, how to run
├── requirements.txt           # All Python libraries (pinned versions)
├── .gitignore                 # Ignore data/, models/, .env, __pycache__
├── .env.example               # Shows needed keys (OPENAI_API_KEY=...) but no real key
├── config.yaml                # Shared settings: seeds, paths, thresholds, model names
│
├── data/                      # NOT pushed to GitHub (too big). Shared via Drive.
│   ├── raw/                   # Original downloads, never edited
│   │   ├── salminen/
│   │   ├── opspam/
│   │   ├── uci_roman_urdu/
│   │   └── ruwv_nsr/
│   ├── interim/               # Cleaned but not yet split
│   ├── processed/             # Final train/val/test CSVs
│   │   ├── en_train.csv, en_val.csv, en_test.csv
│   │   └── ur_train.csv, ur_val.csv, ur_test.csv
│   └── synthetic/             # LLM-made Roman Urdu + the manually checked sample
│
├── src/                       # All real code lives here (importable Python package)
│   ├── data/
│   │   ├── load.py            # One loader per dataset → same column format
│   │   ├── clean.py           # lowercase, URL/noise removal
│   │   ├── normalize_ur.py    # Roman Urdu spelling-variant normalization
│   │   ├── synthetic.py       # LLM translate/transliterate to Roman Urdu
│   │   └── split.py           # Stratified split by label + category
│   │
│   ├── models/
│   │   ├── baseline.py        # TF-IDF + Logistic Regression
│   │   ├── transformer.py     # Fine-tuning BERT / XLM-R (shared training code)
│   │   ├── category_model.py  # Stage 1: predict category
│   │   ├── fake_model.py      # Stage 2: text + category → fakeness score
│   │   └── zero_shot_llm.py   # Optional LLM baseline
│   │
│   ├── explain/
│   │   ├── model_evidence.py  # LR coefficients, token attributions (SHAP/Captum)
│   │   ├── linguistic_cues.py # Repetition, exaggerated praise, no product detail...
│   │   └── generate.py        # Combines evidence → short readable explanation
│   │
│   ├── evaluate/
│   │   ├── metrics.py         # Acc, P, R, F1, ROC-AUC, confusion matrix
│   │   ├── per_category.py    # Per-category F1, text-only vs category-aware
│   │   └── cross_lingual.py   # Train EN → test UR and reverse
│   │
│   ├── pipeline.py            # THE glue: batch of reviews → category → score → label → explanation
│   └── utils.py               # Seeds, logging, file helpers
│
├── scripts/                   # Command-line entry points (thin wrappers around src/)
│   ├── 01_prepare_data.py
│   ├── 02_train_category.py
│   ├── 03_train_fake.py
│   ├── 04_evaluate.py
│   └── 05_run_explanations.py
│
├── app/
│   └── streamlit_app.py       # Web UI: paste/upload reviews → table with results
│
├── notebooks/                 # Exploration only (EDA, error analysis, plots)
│   ├── 01_eda_english.ipynb
│   ├── 02_eda_roman_urdu.ipynb
│   └── 03_error_analysis.ipynb
│
├── models/                    # Saved checkpoints (NOT in GitHub, share via Drive/HF)
│
├── results/
│   ├── metrics/               # JSON/CSV of every experiment's scores
│   ├── figures/               # Confusion matrices, ROC curves for the report
│   └── human_eval/            # Explanation rating sheets (1–5 scores)
│
├── tests/
│   └── test_pipeline.py       # A few quick checks that nothing is broken
│
└── docs/
    ├── proposal.pdf
    ├── FLOW.md                # Easy explanation of the flow: what, why, how
    ├── report/                # Final report drafts
    └── notes.md               # Decisions log ("we chose X because Y")
```

## Folder guide
| Folder | What lives there | Owner |
|---|---|---|
| `src/data/` | loading, cleaning, Roman Urdu normalization, synthetic data, splits | Member A |
| `src/models/` | baseline, transformers, category model, fake model | Member B |
| `src/explain/`, `src/evaluate/`, `app/` | explanations, metrics, web UI | Member C |
| `src/pipeline.py` | glues everything together (everyone depends on it) | shared |
| `scripts/` | command-line steps, run in numbered order | shared |
| `docs/` | flow explanation, decisions log, report drafts | shared |
