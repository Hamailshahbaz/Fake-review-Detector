"""Web demo.  (Member C)

Run: streamlit run app/streamlit_app.py

TODO:
- Text area: paste one review per line. File upload: CSV with a "text" column.
- Button "Analyze" -> call src.pipeline.run_pipeline(reviews).
- Show a table: review | category | fake score | label | explanation.
- Colour the label (red = fake, green = genuine). Add a threshold slider (optional).
- Cache model loading with @st.cache_resource so the app stays fast.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import streamlit as st
from src.pipeline import run_pipeline

st.title("Fake Review Detector (English + Roman Urdu)")
text = st.text_area("Paste reviews, one per line")
if st.button("Analyze") and text.strip():
    reviews = [r for r in text.splitlines() if r.strip()]
    results = run_pipeline(reviews)
    st.dataframe([{"review": r, **res} for r, res in zip(reviews, results)])
