# Job Recommendation & Resume Intelligence System

Match anonymized / synthetic resumes to a public job catalog with TF-IDF, BM25, MiniLM+FAISS, a logistic fusion layer, and a MiniLM cross-encoder rerank.

Phases 1–2 are dataset foundation and quality audit. Phase 3 trains the matchers on this MacBook (Apple M3, 16 GB).

## How to run (clone → recommend)

Do **not** install into a global Python or the MCL135 course `.venv`.

```bash
git clone https://github.com/DivyanshuHeroo/Job-Recommendation-System-.git
cd Job-Recommendation-System-
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Raw jobs/resumes and large indexes are **not** in git (GitHub size + PII). Rebuild locally:

```bash
# 1. Download sources listed in data/dataset_documentation/dataset_report.md
#    Kaggle is optional. If you use it, put kaggle.json in ~/.kaggle/ — never in this repo.
python src/build_master_datasets.py

# 2. Phase 2 cleaned copies (does not overwrite masters)
python src/phase2_clean_datasets.py

# 3. Skill + years features, then indexes / fusion / eval
python src/phase3_features.py
python src/phase3_train.py   # ~20 min on M3 MPS; writes models/metrics.json

# 4. Recommend for one resume_id (no PII printed)
python src/phase3_infer.py --resume-id RES000195 --topk 10
# skip cross-encoder:
python src/phase3_infer.py --resume-id RES000195 --topk 10 --no-ce

# 5. Local UI — upload your own PDF/text (this MacBook only)
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
# open http://127.0.0.1:8501
```

First train downloads `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` from Hugging Face.

## What is in git vs local-only

Tracked: source (`src/`), notebooks, reports, `requirements.txt`, small model metadata (`skill_normalization_policy.json`, `fusion_logreg.joblib`, `tfidf_vectorizer.joblib`, `job_ids.npy`, `metrics.json`, `splits.json`).

Ignored: `.venv/`, `.env`, `kaggle.json`, credentials, `data/raw|interim|processed` dumps (csv/parquet), FAISS / BM25 indexes, embedding `.npy`, and Hugging Face weight folders (`sbert_minilm/`, `cross_encoder_minilm/`). Git LFS is not used.

## Project structure

```
job-recommendation-system/
├── data/                   # local dumps; only gitkeep + dataset_documentation in git
├── notebooks/              # Phase 1–2 EDA
├── src/
│   ├── build_master_datasets.py
│   ├── phase2_clean_datasets.py
│   ├── phase3_features.py
│   ├── phase3_train.py
│   └── phase3_infer.py
├── models/                 # small artifacts in git; indexes rebuilt by phase3_train.py
├── reports/
└── docs/
```

## Notebooks

```bash
cd notebooks
jupyter notebook
```

- `01`–`03` Phase 1 EDA
- `05`–`08` Phase 2 quality audit (jobs, resumes, skills, job–resume compatibility)

These notebooks do not train models.

## Sources (download locally)

| Kind | Dataset | License |
|---|---|---|
| Jobs | `lang-uk/recruitment-dataset-job-descriptions-english` (Djinni) | MIT |
| Jobs | `minmaxxxer/job-postings-with-salaries` | research-use compilation |
| Jobs | `ranaatef/job-descriptions` | not clearly stated |
| Jobs | `priyaagarwal19/Jobs-tabular-dataset` | Apache-2.0 |
| Jobs / resumes | `michaelozon/candidate-matching-synthetic` | MIT (synthetic) |
| Resumes | `lang-uk/recruitment-dataset-candidate-profiles-english` | MIT |
| Skills | ESCO v1.2.1 English CSV | CC BY 4.0 |
| Occupations / skills | O*NET 31.0 CSV | CC BY 4.0 |

See `data/dataset_documentation/dataset_report.md` for exact download steps. Do not paste API tokens into the repo or chat.

## Phase 3 results (short)

On 47,999 jobs + 5,000 resumes, weak label = exact casefold title match.

Real **test** (600 queries): fusion MRR **0.36**, fusion+CE MRR **0.45**, nDCG@5 **0.22 → 0.29**. Recall@5 stays low (~0.03) because popular titles have many relevant jobs.

Full tables: `reports/phase3_model_report.md` and `models/metrics.json`.

## Privacy and licensing

- Never scrape LinkedIn / Naukri / Indeed private resumes.
- Djinni CVs are a published anonymized research corpus (MIT). Residual names can still appear in local files. They are not committed.
- Synthetic rows are labeled `SYNTHETIC` / `is_synthetic`. Do not present them as real people.
- O*NET and ESCO are CC BY 4.0; cite USDOL/ETA and the European Commission.
- No Kaggle tokens, `.env` files, or credentials are stored in this project.
