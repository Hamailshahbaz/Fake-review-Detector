"""Train / validation / test split.  (Owner: Member A)

TODO: stratified_split(df, train, val, test, seed)
- Stratify by label AND category together (combine them into one key column).
- Do the split BEFORE any tuning or feature building -> no test-set leakage.
- For OpSpam (tiny) consider keeping it as an extra test set or cross-validation.
- Save en_train/val/test.csv and ur_train/val/test.csv into data/processed/.
- Print a small table (counts per label and per category) to confirm balance.
"""

from sklearn.model_selection import train_test_split

def stratified_split(df, train=0.8, val=0.1, test=0.1, seed=42):
    raise NotImplementedError


def split_data(df):
    # combine label + category into one column to stratify on both
    df["strat"] = df["category"] + "_" + df["label"].astype(str)

    # first split: 70% train, 30% temp
    train, temp = train_test_split(df, test_size=0.30, stratify=df["strat"], random_state=42)

    # second split: temp → 15% val, 15% test
    val, test = train_test_split(temp, test_size=0.50, stratify=temp["strat"], random_state=42)

    # remove the helper column
    train = train.drop(columns=["strat"]).reset_index(drop=True)
    val = val.drop(columns=["strat"]).reset_index(drop=True)
    test = test.drop(columns=["strat"]).reset_index(drop=True)

    return train, val, test