#!/usr/bin/env python3
"""Train job–resume matchers: TF-IDF, BM25, MiniLM+FAISS, fusion, cross-encoder rerank.

Uses Phase 2 cleaned copies. Does not modify raw files. Synthetic CVs stay in a
separate eval bucket and are never used to fit vectorizers or fusion weights.
"""
from __future__ import annotations

import json
import math
import random
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

import faiss
import joblib
import numpy as np
import pandas as pd
import bm25s
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "data" / "processed" / "phase3"
MODELS = ROOT / "models"
IST = timezone(timedelta(hours=5, minutes=30))
SEED = 42
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CE_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_RETRIEVE = 100
TOP_RERANK = 20
# Hardware: 16 GB M3, ~22 GB free disk. Full 47,999 jobs unless encode OOMs.
MAX_JOBS_FOR_DENSE = 47999


def now() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d %H:%M %Z")


def device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def job_text(row) -> str:
    parts = [row.job_title, row.extracted_skills, row.job_description]
    return " ".join(str(p) for p in parts if pd.notna(p) and str(p).strip())


def resume_text(row) -> str:
    parts = [row.job_titles, row.extracted_skills, row.experience, row.resume_text]
    return " ".join(str(p) for p in parts if pd.notna(p) and str(p).strip())


def title_key(value) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().casefold())


def skill_set(value) -> set[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)) or not str(value).strip():
        return set()
    return {p for p in str(value).split("|") if p}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / len(a | b)


def exp_compat(resume_y, job_y) -> float:
    if resume_y is None or job_y is None or (isinstance(resume_y, float) and np.isnan(resume_y)) or (
        isinstance(job_y, float) and np.isnan(job_y)
    ):
        return 0.5
    if resume_y >= job_y:
        return 1.0
    if job_y <= 0:
        return 1.0
    return max(0.0, float(resume_y) / float(job_y))


def split_resumes(res: pd.DataFrame) -> dict:
    rng = np.random.default_rng(SEED)
    real = res.loc[~res.is_synthetic].copy()
    syn = res.loc[res.is_synthetic].copy()
    real_ids = real.resume_id.tolist()
    rng.shuffle(real_ids)
    n = len(real_ids)
    n_train, n_val = int(0.60 * n), int(0.20 * n)
    train = real_ids[:n_train]
    val = real_ids[n_train : n_train + n_val]
    test = real_ids[n_train + n_val :]
    syn_ids = syn.resume_id.tolist()
    rng.shuffle(syn_ids)
    return {
        "train_real": train,
        "val_real": val,
        "test_real": test,
        "eval_synthetic": syn_ids,
        "n_real": int(len(real)),
        "n_synthetic": int(len(syn)),
        "seed": SEED,
        "note": "Synthetic CVs are never used to fit TF-IDF, BM25, or fusion weights.",
    }


def relevant_job_indices(resume_row, job_title_keys: np.ndarray) -> np.ndarray:
    key = title_key(resume_row.job_titles)
    if not key:
        return np.array([], dtype=np.int64)
    return np.flatnonzero(job_title_keys == key)


def metrics_at_k(ranked: list[int], relevant: set[int], ks=(5, 10, 20, 50)) -> dict:
    out = {}
    if not relevant:
        for k in ks:
            out[f"recall@{k}"] = None
            out[f"ndcg@{k}"] = None
        out["mrr"] = None
        out["n_relevant"] = 0
        return out
    rr = 0.0
    for i, jid in enumerate(ranked, start=1):
        if jid in relevant:
            rr = 1.0 / i
            break
    out["mrr"] = rr
    out["n_relevant"] = len(relevant)
    for k in ks:
        top = ranked[:k]
        hits = sum(1 for j in top if j in relevant)
        out[f"recall@{k}"] = hits / len(relevant)
        dcg = sum(1.0 / math.log2(i + 1) for i, j in enumerate(top, start=1) if j in relevant)
        ideal_hits = min(len(relevant), k)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
        out[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return out


def mean_metrics(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if k != "n_relevant"] if rows else []
    out = {}
    usable = [r for r in rows if r.get("n_relevant", 0) > 0]
    out["n_queries"] = len(rows)
    out["n_queries_with_relevant"] = len(usable)
    for k in keys:
        vals = [r[k] for r in usable if r.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def retrieve_tfidf(vec, job_mat, query_text, k: int) -> tuple[np.ndarray, np.ndarray]:
    q = vec.transform([query_text])
    scores = (q @ job_mat.T).toarray().ravel()
    if k >= len(scores):
        idx = np.argsort(-scores)
    else:
        idx = np.argpartition(-scores, k)[:k]
        idx = idx[np.argsort(-scores[idx])]
    return idx.astype(np.int64), scores[idx]


def retrieve_dense(index, q_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    q = q_emb.astype(np.float32).reshape(1, -1)
    faiss.normalize_L2(q)
    scores, idx = index.search(q, k)
    return idx[0].astype(np.int64), scores[0]


def encode_texts(model, texts: list[str], batch: int, dev: str) -> np.ndarray:
    return model.encode(
        texts,
        batch_size=batch,
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 32,
        device=dev,
        normalize_embeddings=False,
    ).astype(np.float32)


def build_fusion_matrix(cands: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    X = np.array(
        [
            [
                c["tfidf"],
                c["bm25"],
                c["dense"],
                c["skill_jaccard"],
                c["exp_compat"],
            ]
            for c in cands
        ],
        dtype=np.float32,
    )
    y = np.array([c["y"] for c in cands], dtype=np.int32)
    return X, y


def candidate_features(i, resume_row, jobs, tfidf_s, bm25_s, dense_s) -> dict:
    jr = jobs.iloc[i]
    return {
        "idx": int(i),
        "tfidf": float(tfidf_s),
        "bm25": float(bm25_s),
        "dense": float(dense_s),
        "skill_jaccard": jaccard(skill_set(resume_row.extracted_skills), skill_set(jr.extracted_skills)),
        "exp_compat": exp_compat(resume_row.years_experience, jr.years_required),
        "y": int(title_key(resume_row.job_titles) == title_key(jr.job_title) and title_key(jr.job_title) != ""),
    }


def minmax(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    MODELS.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_parquet(FEAT / "jobs_features.parquet")
    res = pd.read_parquet(FEAT / "resumes_features.parquet")
    hardware = {
        "machine": "Apple M3, 16 GB RAM, 8 cores",
        "disk_free_at_train_note": "~22 GB free; MiniLM + CE only, no large LLMs",
        "jobs_in_index": int(len(jobs)),
        "subsampled": False,
        "max_jobs_for_dense": MAX_JOBS_FOR_DENSE,
    }
    if len(jobs) > MAX_JOBS_FOR_DENSE:
        jobs = jobs.iloc[:MAX_JOBS_FOR_DENSE].copy()
        hardware["subsampled"] = True

    splits = split_resumes(res)
    res_by_id = res.set_index("resume_id", drop=False)
    job_texts = [job_text(r) for r in jobs.itertuples(index=False)]
    job_title_keys = np.array([title_key(t) for t in jobs.job_title.tolist()])

    print("Fitting TF-IDF on jobs...", flush=True)
    tfidf = TfidfVectorizer(
        lowercase=True,
        min_df=3,
        max_df=0.85,
        ngram_range=(1, 2),
        max_features=80000,
        dtype=np.float32,
    )
    job_tfidf = tfidf.fit_transform(job_texts)
    joblib.dump(tfidf, MODELS / "tfidf_vectorizer.joblib")

    print("Indexing BM25...", flush=True)
    job_tokens = bm25s.tokenize(job_texts, stopwords="en")
    bm25 = bm25s.BM25()
    bm25.index(job_tokens)
    bm25.save(str(MODELS / "bm25_index"))

    print("Encoding jobs with", DENSE_MODEL, "device", device(), flush=True)
    from sentence_transformers import SentenceTransformer, CrossEncoder

    dev = device()
    embedder = SentenceTransformer(DENSE_MODEL, device=dev)
    job_emb = encode_texts(embedder, job_texts, batch=64, dev=dev)
    job_emb_norm = job_emb.copy()
    faiss.normalize_L2(job_emb_norm)
    index = faiss.IndexFlatIP(job_emb_norm.shape[1])
    index.add(job_emb_norm)
    faiss.write_index(index, str(MODELS / "faiss_jobs.index"))
    np.save(MODELS / "job_embeddings.npy", job_emb_norm)
    np.save(MODELS / "job_ids.npy", jobs.job_id.to_numpy())
    embedder.save(str(MODELS / "sbert_minilm"))

    print("Encoding resumes...", flush=True)
    resume_texts = [resume_text(r) for r in res.itertuples(index=False)]
    resume_emb = encode_texts(embedder, resume_texts, batch=64, dev=dev)
    resume_emb_map = {rid: resume_emb[i] for i, rid in enumerate(res.resume_id.tolist())}
    np.save(MODELS / "resume_embeddings.npy", resume_emb)

    def scores_for_resume(row):
        q = resume_text(row)
        t_idx, t_sc = retrieve_tfidf(tfidf, job_tfidf, q, TOP_RETRIEVE)
        q_tok = bm25s.tokenize([q], stopwords="en")
        b_idx, b_sc = bm25.retrieve(q_tok, k=TOP_RETRIEVE, show_progress=False)
        b_idx = np.asarray(b_idx[0], dtype=np.int64)
        b_sc = np.asarray(b_sc[0], dtype=np.float32)
        q_emb = resume_emb_map[row.resume_id]
        d_idx, d_sc = retrieve_dense(index, q_emb, TOP_RETRIEVE)
        tfidf_map = {int(i): float(s) for i, s in zip(t_idx, t_sc)}
        bm25_map = {int(i): float(s) for i, s in zip(b_idx, b_sc)}
        dense_map = {int(i): float(s) for i, s in zip(d_idx, d_sc)}
        union = list(dict.fromkeys(list(t_idx) + list(b_idx) + list(d_idx)))
        # min-max within this query's candidate pool
        t_all = minmax(np.array([tfidf_map.get(i, 0.0) for i in union], dtype=np.float32))
        b_all = minmax(np.array([bm25_map.get(i, 0.0) for i in union], dtype=np.float32))
        d_all = minmax(np.array([dense_map.get(i, 0.0) for i in union], dtype=np.float32))
        cands = []
        for j, i in enumerate(union):
            cands.append(
                candidate_features(int(i), row, jobs, t_all[j], b_all[j], d_all[j])
            )
        return cands

    print("Collecting fusion training pairs from real train resumes...", flush=True)
    train_cands = []
    for rid in splits["train_real"]:
        row = res_by_id.loc[rid]
        train_cands.extend(scores_for_resume(row))
    X_train, y_train = build_fusion_matrix(train_cands)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    fusion = LogisticRegression(max_iter=500, class_weight="balanced", random_state=SEED)
    fusion.fit(X_train_s, y_train)
    joblib.dump({"model": fusion, "scaler": scaler, "features": ["tfidf", "bm25", "dense", "skill_jaccard", "exp_compat"]}, MODELS / "fusion_logreg.joblib")

    print("Loading cross-encoder", CE_MODEL, flush=True)
    ce = CrossEncoder(CE_MODEL, device=dev, max_length=256)

    def rank_resume(row, use_ce: bool) -> list[int]:
        cands = scores_for_resume(row)
        X = scaler.transform(
            np.array(
                [[c["tfidf"], c["bm25"], c["dense"], c["skill_jaccard"], c["exp_compat"]] for c in cands],
                dtype=np.float32,
            )
        )
        fused = fusion.predict_proba(X)[:, 1]
        order = np.argsort(-fused)
        ranked_idx = [cands[int(i)]["idx"] for i in order]
        if not use_ce:
            return ranked_idx
        top = ranked_idx[:TOP_RERANK]
        pairs = [[resume_text(row)[:2000], job_texts[i][:2000]] for i in top]
        ce_scores = ce.predict(pairs, batch_size=16, show_progress_bar=False)
        top_order = [top[i] for i in np.argsort(-np.asarray(ce_scores))]
        rest = ranked_idx[TOP_RERANK:]
        return top_order + rest

    def eval_split(ids: list[str], use_ce: bool, max_n: int | None = None) -> dict:
        pick = ids if max_n is None else ids[:max_n]
        rows = []
        for rid in pick:
            row = res_by_id.loc[rid]
            rel = set(relevant_job_indices(row, job_title_keys).tolist())
            ranked = rank_resume(row, use_ce=use_ce)
            rows.append(metrics_at_k(ranked, rel))
        return mean_metrics(rows)

    print("Evaluating val (fusion only) ...", flush=True)
    val_fusion = eval_split(splits["val_real"], use_ce=False)
    print("Evaluating test real (fusion) ...", flush=True)
    test_fusion = eval_split(splits["test_real"], use_ce=False)
    print("Evaluating test real (fusion+CE) ...", flush=True)
    test_ce = eval_split(splits["test_real"], use_ce=True)
    print("Evaluating synthetic bucket (fusion+CE) ...", flush=True)
    # synthetic: cap at 400 queries for CE wall-clock on this MacBook
    syn_ce = eval_split(splits["eval_synthetic"], use_ce=True, max_n=400)
    syn_fusion = eval_split(splits["eval_synthetic"], use_ce=False, max_n=400)

    # baselines on test real: title tfidf-only already inside fusion; report dense-only
    def eval_dense_only(ids, max_n=None):
        pick = ids if max_n is None else ids[:max_n]
        rows = []
        for rid in pick:
            row = res_by_id.loc[rid]
            rel = set(relevant_job_indices(row, job_title_keys).tolist())
            q_emb = resume_emb_map[row.resume_id]
            idx, _ = retrieve_dense(index, q_emb, 100)
            rows.append(metrics_at_k(idx.tolist(), rel))
        return mean_metrics(rows)

    print("Evaluating dense-only baseline on test real ...", flush=True)
    dense_only = eval_dense_only(splits["test_real"])

    metrics = {
        "generated_at": now(),
        "hardware": hardware,
        "data": {
            "jobs": int(len(jobs)),
            "resumes": int(len(res)),
            "splits": {k: (len(v) if isinstance(v, list) else v) for k, v in splits.items()},
        },
        "models": {
            "tfidf": "sklearn TfidfVectorizer unigrams+bigrams, max_features=80k, fit on jobs only",
            "bm25": "bm25s, English stopwords, indexed on jobs",
            "dense": DENSE_MODEL,
            "faiss": "IndexFlatIP on L2-normalized MiniLM embeddings",
            "fusion": "LogisticRegression on min-max tfidf/bm25/dense + skill Jaccard + experience compatibility; fit on real train resumes only",
            "cross_encoder": CE_MODEL,
        },
        "relevance": "weak label = exact casefold job_title == resume.job_titles",
        "val_real_fusion": val_fusion,
        "test_real_fusion": test_fusion,
        "test_real_fusion_ce": test_ce,
        "test_real_dense_only": dense_only,
        "eval_synthetic_fusion_400": syn_fusion,
        "eval_synthetic_fusion_ce_400": syn_ce,
        "fusion_positive_rate_train": float(y_train.mean()) if len(y_train) else None,
        "fusion_train_pairs": int(len(y_train)),
    }
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (MODELS / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    ce.save(str(MODELS / "cross_encoder_minilm"))
    print(json.dumps({k: metrics[k] for k in metrics if k not in {"data"}}, indent=2)[:4000])
    print("Wrote", MODELS / "metrics.json")


if __name__ == "__main__":
    main()
