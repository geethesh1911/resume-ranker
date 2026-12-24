"""Resume ranker dashboard. Run with: streamlit run app.py"""

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from resume_ranker.dashboard import inputs, results

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Resume ranker", page_icon=":material/fact_check:", layout="wide")
st.title("Resume ranker")
st.caption(
    "Ranks resumes against a job description and shows the evidence behind every score. "
    "Names, contact details, schools, dates and similar details are shown but ignored in scoring. "
    "A person should make every hiring decision."
)

with st.sidebar:
    pool = inputs.choose_resumes(ROOT / "resumes")
    weights = inputs.choose_weights()
jd_text = inputs.enter_job_description(ROOT / "examples" / "job_descriptions")
query, wanted = inputs.edit_requirements(jd_text, weights)
signature = inputs.signature(query, pool)
inputs.rank_button(pool, query, signature)
if "run" in st.session_state:
    results.show(st.session_state.run, wanted, is_current=st.session_state.run["signature"] == signature)
