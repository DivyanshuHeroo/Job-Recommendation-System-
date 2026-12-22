"""Load Phase 3 indexes once and rank jobs for uploaded resume text. Never log resume contents."""
from __future__ import annotations

import logging
from pathlib import Path

import bm25s
import faiss
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder, SentenceTransformer

from phase3_features import (
    SKILLS_PATH,
    build_keyword_processor,
    extract_skills,
    parse_resume_years,
)

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "data" / "processed" / "phase3"
MODELS = ROOT / "models"
TOP_RETRIEVE = 100
TOP_RERANK = 20
MAX_CHARS = 80_000

log = logging.getLogger("jrs.recommend")


def job_text(row) -> str:
    parts = [row.job_title, row.extracted_skills, row.job_description]
    return " ".join(str(p) for p in parts if pd.notna(p) and str(p).strip())


def skill_set(value) -> set[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)) or not str(value).strip():
        return set()
    return {p for p in str(value).split("|") if p}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def exp_compat(resume_y, job_y) -> float:
    if resume_y is None or job_y is None or pd.isna(resume_y) or pd.isna(job_y):
        return 0.5
    if resume_y >= job_y:
        return 1.0
    if job_y <= 0:
        return 1.0
    return max(0.0, float(resume_y) / float(job_y))


def minmax(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def pdf_bytes_to_text(data: bytes) -> str:
    import fitz

    with fitz.open(stream=data, filetype="pdf") as doc:
        return "\n".join(page.get_text("text") for page in doc)


def bytes_to_text(data: bytes, filename: str) -> str:
    name = (filename or "").lower()
    if name.endswith(".pdf") or data[:5] == b"%PDF-":
        return pdf_bytes_to_text(data)
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


class Recommender:
    def __init__(self) -> None:
        jobs = pd.read_parquet(FEAT / "jobs_features.parquet")
        skills = pd.read_csv(SKILLS_PATH, low_memory=False)
        self.kp, _ = build_keyword_processor(skills)
        self.jobs = jobs
        self.job_texts = [job_text(r) for r in jobs.itertuples(index=False)]
        self.tfidf = joblib.load(MODELS / "tfidf_vectorizer.joblib")
        self.job_mat = self.tfidf.transform(self.job_texts)
        self.bm25 = bm25s.BM25.load(str(MODELS / "bm25_index"), load_corpus=False)
        self.faiss = faiss.read_index(str(MODELS / "faiss_jobs.index"))
        self.embedder = SentenceTransformer(str(MODELS / "sbert_minilm"))
        self.ce = CrossEncoder(str(MODELS / "cross_encoder_minilm"))
        self.fusion = joblib.load(MODELS / "fusion_logreg.joblib")
        log.info("engine ready jobs=%s", len(jobs))

    def recommend(self, text: str, topk: int = 10, use_ce: bool = True) -> dict:
        raw = (text or "").strip()
        n_chars = len(raw)
        if n_chars < 40:
            raise ValueError("Need more resume text (paste or upload a PDF/txt).")
        raw = raw[:MAX_CHARS]
        skills = extract_skills(raw, self.kp)
        years = parse_resume_years(None, raw)
        q = " ".join(s for s in (" | ".join(skills), raw) if s)
        topk = int(max(1, min(topk, 50)))
        log.info(
            "recommend n_chars=%s n_skills=%s years=%s topk=%s ce=%s",
            n_chars,
            len(skills),
            None if years is None else round(float(years), 2),
            topk,
            use_ce,
        )

        tfidf_scores = (self.tfidf.transform([q]) @ self.job_mat.T).toarray().ravel()
        t_idx = np.argpartition(-tfidf_scores, min(TOP_RETRIEVE, len(tfidf_scores) - 1))[:TOP_RETRIEVE]

        tokens = bm25s.tokenize([q], stopwords="en", show_progress=False)
        b_idx, b_sc = self.bm25.retrieve(tokens, k=TOP_RETRIEVE, show_progress=False)
        b_idx = np.asarray(b_idx[0])
        b_sc = np.asarray(b_sc[0])

        q_emb = self.embedder.encode([q], convert_to_numpy=True).astype(np.float32)
        faiss.normalize_L2(q_emb)
        d_sc, d_idx = self.faiss.search(q_emb, TOP_RETRIEVE)
        d_idx, d_sc = d_idx[0], d_sc[0]

        tfidf_map = {int(i): float(tfidf_scores[i]) for i in t_idx}
        bm25_map = {int(i): float(s) for i, s in zip(b_idx, b_sc)}
        dense_map = {int(i): float(s) for i, s in zip(d_idx, d_sc) if int(i) >= 0}
        union = list(dict.fromkeys([int(i) for i in list(t_idx) + list(b_idx) + list(d_idx) if int(i) >= 0]))
        t_all = minmax(np.array([tfidf_map.get(i, 0.0) for i in union]))
        b_all = minmax(np.array([bm25_map.get(i, 0.0) for i in union]))
        d_all = minmax(np.array([dense_map.get(i, 0.0) for i in union]))
        rskills = set(skills)
        X = []
        for j, i in enumerate(union):
            jr = self.jobs.iloc[i]
            X.append(
                [
                    t_all[j],
                    b_all[j],
                    d_all[j],
                    jaccard(rskills, skill_set(jr.extracted_skills)),
                    exp_compat(years, jr.years_required),
                ]
            )
        fused = self.fusion["model"].predict_proba(
            self.fusion["scaler"].transform(np.array(X, dtype=np.float32))
        )[:, 1]
        order = [union[i] for i in np.argsort(-fused)]
        top = order[:TOP_RERANK]
        if use_ce:
            pairs = [[q[:2000], self.job_texts[i][:2000]] for i in top]
            ce_scores = self.ce.predict(pairs, show_progress_bar=False)
            top = [top[i] for i in np.argsort(-np.asarray(ce_scores))]
            ranked = top + [i for i in order if i not in top]
        else:
            ranked = order

        recs = []
        for rank, i in enumerate(ranked[:topk], start=1):
            jr = self.jobs.iloc[i]
            overlap = sorted(rskills & skill_set(jr.extracted_skills))[:12]
            recs.append(
                {
                    "rank": rank,
                    "job_id": str(jr.job_id),
                    "job_title": None if pd.isna(jr.job_title) else str(jr.job_title),
                    "company_name": None if pd.isna(jr.company_name) else str(jr.company_name),
                    "skill_overlap": overlap,
                    "location": None if pd.isna(jr.location) else str(jr.location),
                    "years_required": None if pd.isna(jr.years_required) else float(jr.years_required),
                }
            )
        return {
            "n_chars": n_chars,
            "n_skills": len(skills),
            "skills_sample": skills[:24],
            "years_experience": None if years is None else float(years),
            "recommendations": recs,
        }


_ENGINE: Recommender | None = None


def get_recommender() -> Recommender:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Recommender()
    return _ENGINE
