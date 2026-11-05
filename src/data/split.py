"""Train / validation / test split.  (Owner: Member A)

TODO: stratified_split(df, train, val, test, seed)
- Stratify by label AND category together (combine them into one key column).
- Do the split BEFORE any tuning or feature building -> no test-set leakage.
- For OpSpam (tiny) consider keeping it as an extra test set or cross-validation.
- Save en_train/val/test.csv and ur_train/val/test.csv into data/processed/.
- Print a small table (counts per label and per category) to confirm balance.
"""


def stratified_split(df, train=0.8, val=0.1, test=0.1, seed=42):
    raise NotImplementedError
