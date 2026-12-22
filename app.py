"""Local Streamlit UI: upload a resume, rank jobs. Resume text is never logged or saved."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from recommend_engine import bytes_to_text, get_recommender  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")
logging.getLogger("jrs.recommend").setLevel(logging.INFO)
# Keep resume contents out of library debug dumps.
for noisy in ("httpx", "urllib3", "transformers", "sentence_transformers"):
    logging.getLogger(noisy).setLevel(logging.ERROR)


st.set_page_config(page_title="Job recommendations", page_icon="🗂️", layout="wide")
st.title("Job recommendations")
st.caption(
    "Runs only on this MacBook at 127.0.0.1. Uploads stay in memory for this request. "
    "Resume text is not written to logs or disk."
)


@st.cache_resource(show_spinner="Loading job indexes (first visit takes a bit)…")
def engine():
    return get_recommender()


engine()

with st.sidebar:
    st.subheader("Ranking")
    topk = st.slider("How many jobs", min_value=5, max_value=30, value=10, step=5)
    use_ce = st.checkbox("Cross-encoder rerank (slower, usually better)", value=True)
    st.markdown("Catalog: 47,999 jobs · MiniLM + BM25 + TF-IDF + fusion")

uploaded = st.file_uploader(
    "Resume PDF or .txt",
    type=["pdf", "txt", "md"],
    accept_multiple_files=False,
)
pasted = st.text_area("Or paste resume text", height=180, placeholder="Paste here…")

clicked = st.button("Rank jobs", type="primary")

if clicked:
    text = ""
    source = "empty"
    try:
        if uploaded is not None:
            data = uploaded.getvalue()
            text = bytes_to_text(data, uploaded.name or "")
            source = "upload"
            logging.getLogger("jrs.recommend").info(
                "upload bytes=%s suffix=%s",
                len(data),
                Path(uploaded.name or "").suffix.lower(),
            )
        elif pasted.strip():
            text = pasted
            source = "paste"
            logging.getLogger("jrs.recommend").info("paste n_chars=%s", len(pasted))
    except Exception:
        logging.getLogger("jrs.recommend").exception("failed to read upload")
        st.error("Could not read that file. Try a text PDF or paste the text.")
        st.stop()

    if source == "empty" or not text.strip():
        st.warning("Upload a PDF/txt or paste resume text first.")
        st.stop()

    try:
        rec = engine()
        with st.spinner("Ranking against the job catalog…"):
            result = rec.recommend(text, topk=topk, use_ce=use_ce)
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()
    except Exception:
        logging.getLogger("jrs.recommend").exception("recommend failed")
        st.error("Ranking failed. Check that Phase 3 models exist locally.")
        st.stop()

    years = result["years_experience"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Resume characters", result["n_chars"])
    c2.metric("Skills matched", result["n_skills"])
    c3.metric("Years parsed", "—" if years is None else f"{years:g}")
    if result["skills_sample"]:
        st.write("**Extracted skills (sample)**")
        st.write(", ".join(result["skills_sample"]))

    rows = []
    for item in result["recommendations"]:
        rows.append(
            {
                "rank": item["rank"],
                "title": item["job_title"],
                "company": item["company_name"],
                "location": item["location"],
                "years required": item["years_required"],
                "skill overlap": ", ".join(item["skill_overlap"]),
                "job id": item["job_id"],
            }
        )
    st.subheader("Ranked jobs")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
