# Phase 3 — Matching models

22 December 2026, Asia/Calcutta. Trained on this MacBook (Apple M3, 16 GB, MPS). Full Phase 2 cleaned catalog: **47,999 jobs** (not subsampled) and **5,000 resumes**.

Raw masters were not modified. Features come from `data/processed/phase2/jobs_master_clean.csv` and `resumes_master_clean.csv`.

---

## 1. What was trained

| Stage | Model | Fit on |
|---|---|---|
| Sparse lexical | sklearn `TfidfVectorizer`, unigrams+bigrams, `max_features=80_000`, `min_df=3`, `max_df=0.85` | job texts only |
| Sparse lexical | `bm25s` English stopwords | job texts only |
| Dense retrieval | `sentence-transformers/all-MiniLM-L6-v2` + FAISS `IndexFlatIP` (L2-normalized) | all 47,999 jobs encoded on MPS |
| Fusion | `LogisticRegression` on 5 features | **real train resumes only** |
| Rerank | `cross-encoder/ms-marco-MiniLM-L-6-v2` | not fine-tuned; reranks top 20 |

Fusion features (min-max of the three retrievers within the candidate union, plus two structured scores):

1. TF-IDF cosine-like dot product
2. BM25
3. MiniLM inner product
4. Skill Jaccard on extracted canonical skill names
5. Experience compatibility (`resume_years / job_years`, clipped, 0.5 if missing)

Synthetic CVs (2,000) are **eval-only**. They never fit TF-IDF, BM25, or fusion weights.

## 2. Splits (seed 42)

Real Djinni-anonymized resumes (3,000): 60 / 20 / 20 → **1,800 train / 600 val / 600 test**.

Synthetic: 2,000 held out. Cross-encoder eval on synthetic was capped at **400** queries.

IDs: `models/splits.json`.

## 3. Skill normalization (logged)

Policy file: `models/skill_normalization_policy.json`.

- Taxonomy aliases only (`alternative_names` ∪ `normalized_skill_name`). Similar-but-distinct names are **not** merged (e.g. Python vs Python (programming)).
- Unicode NFKC, casefold, collapse whitespace; strip outer punctuation except `+ # . -`.
- flashtext longest-match, word-boundary; aliases shorter than 3 dropped except whitelist `{c, c#, r, go}`. Noisy shorts `{j, xv}` dropped.
- Structured skill fields are unioned with text matches.
- Lexicon: 22,885 taxonomy rows → 108,407 aliases, 22,741 canonical; 918 conflicting aliases kept first.

Extraction (Phase 3 features):

| | rows | with ≥1 extracted skill | median skills | years non-null |
|---|---|---|---|---|
| Jobs | 47,999 | 47,954 | 11 | 42,846 |
| Resumes | 5,000 | 4,956 | 9 | 5,000 |

Years parser: first `N years/yrs` in text; jobs also map experience buckets (`junior`→1, `senior`→5, …).

## 4. Weak labels

A job is relevant iff `casefold(job_title) == casefold(resume.job_titles)` after whitespace collapse.

This is a **production-like proxy**, not human judgments. Title-in-text retrieval inflates metrics. About 74% of real test queries have ≥1 catalog title match (444 / 600). A popular title can have hundreds of relevant jobs, so **recall@5 is structurally low**.

## 5. Metrics

Averages over queries that have at least one relevant job. Hardware: M3 MPS, ~20 minutes wall time (`phase3_train.py` exit 0 at 16:54 IST).

### Real validation (fusion only, 600 queries, 442 with labels)

| | fusion |
|---|---|
| MRR | 0.372 |
| recall@5 | 0.020 |
| nDCG@5 | 0.210 |
| recall@10 | 0.037 |
| nDCG@10 | 0.206 |
| recall@20 | 0.063 |
| nDCG@20 | 0.197 |
| recall@50 | 0.125 |
| nDCG@50 | 0.197 |

### Real test (600 queries, 444 with labels)

| | dense only | fusion | fusion + CE rerank top 20 |
|---|---|---|---|
| MRR | 0.352 | 0.363 | **0.454** |
| recall@5 | 0.027 | 0.021 | **0.034** |
| nDCG@5 | 0.209 | 0.217 | **0.285** |
| recall@10 | 0.041 | 0.037 | **0.052** |
| nDCG@10 | 0.205 | 0.206 | **0.258** |
| recall@20 | 0.067 | 0.069 | 0.069 |
| nDCG@20 | 0.200 | 0.200 | 0.223 |
| recall@50 | 0.121 | 0.129 | 0.129 |
| nDCG@50 | 0.196 | 0.200 | 0.217 |

Cross-encoder cannot change recall@20 / @50 (it only reorders the top 20). It does lift early precision (MRR, nDCG@5).

### Synthetic eval (400 queries; all have title matches)

| | fusion | fusion + CE |
|---|---|---|
| MRR | 0.907 | **0.974** |
| recall@5 | 0.192 | 0.199 |
| nDCG@5 | 0.826 | 0.884 |
| recall@10 | 0.347 | 0.361 |
| nDCG@10 | 0.769 | 0.814 |
| recall@20 | 0.467 | 0.467 |
| nDCG@20 | 0.689 | 0.707 |
| recall@50 | 0.522 | 0.522 |
| nDCG@50 | 0.628 | 0.641 |

Synthetic scores are much higher because those CVs were generated against the same title templates as synthetic jobs. Do not treat them as a real-world estimate.

Fusion training pairs: 417,962 (positive rate 6.7%). Learned logistic weights on standardized features:

| feature | coefficient |
|---|---|
| dense | +0.555 |
| tfidf | +0.401 |
| exp_compat | +0.075 |
| skill_jaccard | −0.114 |
| bm25 | −0.168 |

Negative BM25 / Jaccard weights are expected under **title-match labels**: lexical BM25 and generic skill overlap fire on many non-title-matching jobs. Dense + TF-IDF (title-heavy text) dominate. This is a label artifact, not proof that skills are useless.

## 6. Artifacts

| Path | In git? | Notes |
|---|---|---|
| `models/skill_normalization_policy.json` | yes | small |
| `models/fusion_logreg.joblib` | yes | ~1 KB |
| `models/tfidf_vectorizer.joblib` | yes | 2.9 MB |
| `models/job_ids.npy` | yes | 563 KB |
| `models/metrics.json` | yes | |
| `models/splits.json` | yes | resume_id lists only |
| `models/faiss_jobs.index` | **no** | 70 MB; rebuild |
| `models/job_embeddings.npy` | **no** | 70 MB |
| `models/resume_embeddings.npy` | **no** | 7.3 MB |
| `models/bm25_index/` | **no** | 66 MB |
| `models/sbert_minilm/` | **no** | 87 MB Hugging Face snapshot |
| `models/cross_encoder_minilm/` | **no** | 87 MB Hugging Face snapshot |

Git LFS is not set up. Files over GitHub’s practical ~100 MB cap stay local. Rebuild:

```bash
source .venv/bin/activate
python src/phase3_features.py
python src/phase3_train.py
```

## 7. Inference smoke (no PII)

```bash
python src/phase3_infer.py --resume-id RES000195 --topk 5
```

`--no-ce` skips the cross-encoder. Output is JSON: `resume_id`, title, years, ranked `job_id` / `job_title` / `company_name` / skill overlap. Resume text, emails, and names are not printed.

Smoke on 22 Dec 2026 (fusion only): RES000195, “Junior/Trainee Front-end/React Developer”, top jobs were React front-end roles (e.g. JOB010141 Junior Front-End React Developer).

## 8. Gaps

- No human relevance judgments; title-match labels understate skill-aware ranking.
- Fusion is a linear blend, not a learned two-tower.
- Cross-encoder is off-the-shelf MS MARCO, not job-domain fine-tuned.
- Infer rebuilds the TF-IDF job matrix on each call (acceptable for CLI, not a service).
- Raw datasets, cleaned CSVs, and parquet features are **not** in git; clone + download + `build_master_datasets.py` + Phase 2 clean + Phase 3 scripts are required.
