# The Flow: what we are building, why, and how

## 1. The big picture in one sentence
A user pastes reviews. For each review our system says **what product it is about**, **how likely it is fake**,
**fake or genuine**, and **why**.

```
 reviews (English / Roman Urdu)
        |
        v
 [Clean + normalize text]
        |
        v
 [Stage 1: Category model]  ---> "electronics"
        |
        v
 [Stage 2: Fake model: text + category] ---> fakeness score 0.87 ---> label: fake
        |
        v
 [Explainer] ---> "Fake because: generic praise, no product details..."
```

## 2. Why each part exists

**Category first, then fake detection.**
A real food review ("too salty, fast delivery") looks totally different from a real phone review
("battery lasts two days"). If the model knows the category, it knows what "normal" looks like and can spot
a review that does not fit. This is our main research question: *does adding the category improve detection?*
We prove it by training the same model twice (without and with category) and comparing the scores.

**Why two separate models, not one?**
In real life nobody gives us the category with the review, so we must predict it. Training Stage 2 on the
TRUE category and testing it with the PREDICTED category shows how the system behaves in real use,
and lets us measure how much category mistakes hurt.

**Why English AND Roman Urdu?**
Roman Urdu is used a lot online in Pakistan but has almost no fake-review tools or standard spelling.
That is our "low-resource" contribution. Because no real Roman Urdu fake dataset exists, we build a synthetic
one with an LLM, check a sample by hand, and clearly say in the report that those results need careful reading.

**Why explanations?**
A label alone ("fake") is hard to trust. We combine two kinds of evidence:
(1) what the model looked at (important words), (2) simple writing red flags (repetition, exaggeration,
no product details). Then we check quality by asking teammates to rate explanations from 1 to 5.

**Why a simple baseline before transformers?**
TF-IDF + Logistic Regression trains in seconds. It gives a complete working system early, a score to beat,
and easy explanations. Transformers are the upgrade.

## 3. How to do it, step by step

| Step | Do this | Output | Who |
|---|---|---|---|
| 0 | Create repo, agree on data format and pipeline output | repo + sample data | all |
| 1 | Load, clean, normalize, split data | `data/processed/*.csv` | Ameer Hamza |
| 2 | Baseline: category + fake (text-only and category-aware) | first real numbers | Sana Ahmed |
| 3 | Fine-tune transformers (EN and UR) | better models in `models/` | Sana Ahmed |
| 4 | Build explanations (LR evidence + linguistic cues) | `src/explain/` | Hamail Shahbaz |
| 5 | Connect everything in `pipeline.py` | working end-to-end function | Hamail Shahbaz |
| 6 | Evaluate: metrics, per-category, EN vs UR, cross-lingual, time | `results/` | C |
| 7 | Human evaluation of explanations + error analysis | `results/human_eval/` | Hamail Shahbaz |
| 8 | Streamlit demo, report, final README | submission | Hamail Shahbaz / all |

## 4. Three golden rules
1. **Same data format and same output format for everyone.** This is what lets three people work in parallel.
2. **Test set is touched only at the very end.** Tune on validation data.
3. **Report honestly.** Synthetic Roman Urdu results are marked as synthetic; weak results are still results.

## 5. What "done" looks like
- Category model scores (accuracy, macro-F1).
- Fake-review table: text-only vs category-aware, English vs Roman Urdu (F1, ROC-AUC, precision, recall).
- Cross-lingual numbers.
- Explanation ratings and a short error analysis.
- A working Streamlit app that takes multiple reviews and shows category, score, label and explanation.
