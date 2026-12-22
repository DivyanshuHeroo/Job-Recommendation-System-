# Saved artifacts

Trained on this MacBook (Apple M3, 16 GB). Rebuild indexes after clone:

```bash
source .venv/bin/activate
python src/phase3_features.py
python src/phase3_train.py
```

Tracked in git (small):

- `skill_normalization_policy.json` — ESCO/O*NET match policy
- `fusion_logreg.joblib` — learned score fusion
- `tfidf_vectorizer.joblib` — TF-IDF fitted on jobs
- `job_ids.npy` — job_id order aligned with the FAISS index
- `metrics.json`, `splits.json` — after training finishes

Not in git (too large; created by `phase3_train.py`):

- `faiss_jobs.index`, `job_embeddings.npy`, `bm25_index/`
- `sbert_minilm/`, `cross_encoder_minilm/` (downloaded from Hugging Face)
- `resume_embeddings.npy`
