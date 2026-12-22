#!/usr/bin/env python3
"""Recommend jobs for a resume_id from the Phase 2 cleaned master. No PII printed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import faiss
import joblib
import numpy as np
import pandas as pd
import bm25s
from sentence_transformers import SentenceTransformer, CrossEncoder

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "data" / "processed" / "phase3"
MODELS = ROOT / "models"


def job_text(row) -> str:
    parts = [row.job_title, row.extracted_skills, row.job_description]
    return " ".join(str(p) for p in parts if pd.notna(p) and str(p).strip())


def resume_text(row) -> str:
    parts = [row.job_titles, row.extracted_skills, row.experience, row.resume_text]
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


def main() -> None:
    p = argparse.ArgumentParser(description="Job recommendations for a resume_id")
    p.add_argument("--resume-id", required=True)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--no-ce", action="store_true", help="skip cross-encoder rerank")
    args = p.parse_args()

    jobs = pd.read_parquet(FEAT / "jobs_features.parquet")
    res = pd.read_parquet(FEAT / "resumes_features.parquet")
    if args.resume_id not in set(res.resume_id):
        raise SystemExit(f"Unknown resume_id {args.resume_id}")
    row = res.set_index("resume_id").loc[args.resume_id]
    row = row.copy()
    row["resume_id"] = args.resume_id

    tfidf = joblib.load(MODELS / "tfidf_vectorizer.joblib")
    job_texts = [job_text(r) for r in jobs.itertuples(index=False)]
    job_mat = tfidf.transform(job_texts)
    q = resume_text(row)
    tfidf_scores = (tfidf.transform([q]) @ job_mat.T).toarray().ravel()
    t_idx = np.argpartition(-tfidf_scores, 100)[:100]

    bm25 = bm25s.BM25.load(str(MODELS / "bm25_index"), load_corpus=False)
    b_idx, b_sc = bm25.retrieve(bm25s.tokenize([q], stopwords="en"), k=100, show_progress=False)
    b_idx = np.asarray(b_idx[0])
    b_sc = np.asarray(b_sc[0])

    index = faiss.read_index(str(MODELS / "faiss_jobs.index"))
    embedder = SentenceTransformer(str(MODELS / "sbert_minilm"))
    q_emb = embedder.encode([q], convert_to_numpy=True).astype(np.float32)
    faiss.normalize_L2(q_emb)
    d_sc, d_idx = index.search(q_emb, 100)
    d_idx, d_sc = d_idx[0], d_sc[0]

    tfidf_map = {int(i): float(tfidf_scores[i]) for i in t_idx}
    bm25_map = {int(i): float(s) for i, s in zip(b_idx, b_sc)}
    dense_map = {int(i): float(s) for i, s in zip(d_idx, d_sc)}
    union = list(dict.fromkeys([int(i) for i in list(t_idx) + list(b_idx) + list(d_idx)]))
    t_all = minmax(np.array([tfidf_map.get(i, 0.0) for i in union]))
    b_all = minmax(np.array([bm25_map.get(i, 0.0) for i in union]))
    d_all = minmax(np.array([dense_map.get(i, 0.0) for i in union]))
    rskills = skill_set(row.extracted_skills)
    X = []
    for j, i in enumerate(union):
        jr = jobs.iloc[i]
        X.append(
            [
                t_all[j],
                b_all[j],
                d_all[j],
                jaccard(rskills, skill_set(jr.extracted_skills)),
                exp_compat(row.years_experience, jr.years_required),
            ]
        )
    bundle = joblib.load(MODELS / "fusion_logreg.joblib")
    fused = bundle["model"].predict_proba(bundle["scaler"].transform(np.array(X, dtype=np.float32)))[:, 1]
    order = [union[i] for i in np.argsort(-fused)]
    top = order[:20]
    if not args.no_ce:
        ce = CrossEncoder(str(MODELS / "cross_encoder_minilm"))
        pairs = [[q[:2000], job_texts[i][:2000]] for i in top]
        ce_scores = ce.predict(pairs, show_progress_bar=False)
        top = [top[i] for i in np.argsort(-np.asarray(ce_scores))]
        ranked = top + [i for i in order if i not in top]
    else:
        ranked = order

    out = []
    for rank, i in enumerate(ranked[: args.topk], start=1):
        jr = jobs.iloc[i]
        out.append(
            {
                "rank": rank,
                "job_id": jr.job_id,
                "job_title": jr.job_title,
                "company_name": jr.company_name if pd.notna(jr.company_name) else None,
                "skill_overlap": sorted(rskills & skill_set(jr.extracted_skills))[:12],
                "years_required": None if pd.isna(jr.years_required) else float(jr.years_required),
            }
        )
    print(
        json.dumps(
            {
                "resume_id": args.resume_id,
                "resume_title": row.job_titles,
                "is_synthetic": bool(row.is_synthetic),
                "years_experience": None if pd.isna(row.years_experience) else float(row.years_experience),
                "recommendations": out,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
