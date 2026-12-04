"""Translate en_train.csv into Roman Urdu with gpt-4o-mini.  (Owner: Member A)

Run from the project folder:
    python scripts/roman_urdu.py

Works in chunks of 1000 reviews. Each finished chunk is saved in data/synthetic/chunks/.
If the script stops, just run it again: finished chunks are skipped.
"""
import os
import re
import time
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

SPLIT = "test"      # later: "val", "test"
CHUNK = 1000

load_dotenv(".env")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

PROMPT = """Translate this product review into informal Roman Urdu, the way Pakistani users write reviews online.
Rules:
- Use Roman Urdu written ONLY in English letters (a-z). Never use Urdu script, and do not use Hindi.
- Keep common English words that Pakistanis normally use as they are (e.g. quality, battery, delivery, price, product names).
- Keep the same meaning, tone and length.
- Do NOT fix or improve the writing: keep any repetition, odd phrasing or mistakes as they are.
- If the review stops in the middle of a sentence, stop the translation at the same point too. Do NOT complete the sentence and do NOT add a full stop.
- Output only the translation, nothing else.

Review: {review}"""


def translate(text):
    text = re.sub(r"<[^>]+>", " ", str(text))       # remove HTML before sending
    text = re.sub(r"\s+", " ", text).strip()
    if text == "":
        return ""                                     # review was only HTML

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": PROMPT.format(review=text)}],
                temperature=0.3,
            )
            return response.choices[0].message.content.strip()
        except Exception:
            time.sleep(5)                             # wait 5 seconds, then try again
    return None                                       # failed 3 times


df = pd.read_csv(f"data/processed/en_{SPLIT}.csv")
chunk_dir = f"data/synthetic/chunks_{SPLIT}"
out_path = f"data/synthetic/ru_{SPLIT}.csv"

os.makedirs(chunk_dir, exist_ok=True)

starts = list(range(0, len(df), CHUNK))
todo = [s for s in starts if not os.path.exists(f"{chunk_dir}/{SPLIT}_{s}.csv")]
print(f"{len(starts) - len(todo)} chunks already done, {len(todo)} to go")

chunk_times = []
for n, start in enumerate(todo, 1):
    path = f"{chunk_dir}/{SPLIT}_{start}.csv"
    chunk = df.iloc[start:start + CHUNK].copy()

    t0 = time.time()
    with ThreadPoolExecutor(10) as pool:
        # progress bar shows rows done + time left for this chunk
        chunk["review_text"] = list(tqdm(
            pool.map(translate, chunk["review_text"]),
            total=len(chunk),
            desc=f"Chunk {n}/{len(todo)}",
        ))
    chunk_times.append(time.time() - t0)

    failed = chunk["review_text"].isna().sum()
    if failed > 0:
        print(f"{failed} rows failed in chunk {start}, NOT saved. Run the script again to retry it.")
    else:
        chunk.to_csv(path, index=False, encoding="utf-8")
        print("Saved:", path)

    # estimate time left for all remaining chunks
    left = len(todo) - n
    if left > 0:
        avg = sum(chunk_times) / len(chunk_times)
        mins = avg * left / 60
        print(f"About {mins:.0f} min left for the remaining {left} chunks\n")

# combine all chunks into one file, in the original order
files = [f"{chunk_dir}/{SPLIT}_{s}.csv" for s in range(0, len(df), CHUNK)]
missing = [f for f in files if not os.path.exists(f)]

if missing:
    print(f"{len(missing)} chunks still missing. Run the script again to finish them.")
else:
    ru = pd.concat([pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True)
    ru.to_csv(out_path, index=False, encoding="utf-8")
    print("Done! Saved", out_path, "| Rows:", len(ru))