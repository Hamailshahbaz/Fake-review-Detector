"""Step 1: raw data -> clean data -> train/val/test CSVs.  (Member A)

TODO: load all datasets (src/data/load.py) -> clean -> normalize Roman Urdu ->
(optional) build synthetic set -> stratified split -> save to data/processed/.
Print class/category counts at the end.
"""

import os
import sys
import pandas as pd


# so Python can find the src folder
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.load import load_salminen, load_opspam
from src.data.clean import clean_salminen, clean_opspam
from src.data.split import split_data

RAW = "data/raw"
PROCESSED = "data/processed"

# load + clean
salminen = clean_salminen(load_salminen(RAW))
opspam = clean_opspam(load_opspam(RAW))

# combine + shuffle
english = pd.concat([salminen, opspam], ignore_index=True)
english = english.sample(frac=1, random_state=42).reset_index(drop=True)

os.makedirs(PROCESSED, exist_ok=True)
english.to_csv(os.path.join(PROCESSED, "english_clean.csv"), index=False)

# split + save
train, val, test = split_data(english)
train.to_csv(os.path.join(PROCESSED, "en_train.csv"), index=False)
val.to_csv(os.path.join(PROCESSED, "en_val.csv"), index=False)
test.to_csv(os.path.join(PROCESSED, "en_test.csv"), index=False)

print("Train:", train.shape)
print("Val:", val.shape)
print("Test:", test.shape)
