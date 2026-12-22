# Phase 2 — Data quality audit

6 December 2026, Asia/Calcutta. Exploratory analysis only. No models, embeddings, recommenders, RAG, or frontend.

Masters and raw files were **not** modified. Cleaned copies (where justified) live under `data/processed/phase2/`.

Notebooks (executed, with figures):

- `notebooks/05_comprehensive_job_eda.ipynb`
- `notebooks/06_comprehensive_resume_eda.ipynb`
- `notebooks/07_skills_and_occupation_eda.ipynb`
- `notebooks/08_job_resume_data_compatibility.ipynb`

Figures: `reports/phase2_figures/`.

---

## 1. What data exists

| Table | Rows | Unique IDs | Path |
|---|---|---|---|
| jobs_master | 48,000 | 48,000 | `data/processed/jobs_master.csv` |
| resumes_master | 5,000 | 5,000 | `data/processed/resumes_master.csv` |
| skills_master | 22,885 | 22,885 | `data/processed/skills_master.csv` |
| O*NET occupations | 1,016 | 1,016 codes | `data/raw/occupations/onet_occupation_data.csv` |
| ESCO occupations | 2,942 | 2,942 URIs | `data/raw/occupations/esco_maudgrol_occupations_en.csv` |

Jobs are 87.9% Djinni English IT postings, plus ATS postings with pay (4,346), ranaatef (843), priya original (379), and 240 unique synthetic job templates. Resumes are 3,000 anonymized Djinni profiles and 2,000 labeled synthetic CVs.

Phase 1 notebooks `01`–`03` were left in place.

## 2. Visual findings

**Jobs**

![Missingness](phase2_figures/05_jobs_missing.png)

Education, preferred skills, responsibilities, qualifications, location, country, salary, and employment type are mostly empty. Description, title, source, and id are not.

![Sources](phase2_figures/05_jobs_by_source.png)

![Title groups](phase2_figures/05_jobs_title_groups.png)

Keyword grouping of titles (EDA only, not a stored field): software/backend 6,319; frontend 4,757; QA 3,494; devops/cloud 2,302; product/BA/PM 1,502; mobile 1,484; fullstack 1,316; data engineer 649; data analyst 320; ML/AI/NLP 253; data scientist 212; plus thin tails (security, CV, research, MLOps). **25,177 titles (52%) do not match those tech keywords** — recruiters, sales, design, support, and other Djinni roles.

Description length: min 82, median 1,750, mean 2,221, max 34,702 characters. Four descriptions are under 100 characters; 275 exceed 10,000.

**Resumes**

![Real vs synthetic length](phase2_figures/06_resumes_length_by_type.png)

Synthetic CVs are short and tight (median 440 chars, max 515). Anonymized real CVs are longer and more variable (median 746, max 6,291). Education/degree exist only on synthetic rows. Institution and certifications are 100% missing.

**Skills and occupations**

![Skill sources](phase2_figures/07_skills_by_source.png)

ESCO 13,939 + O*NET software examples 8,753 + 73 synthetic tool strings + small O*NET knowledge/ability/skill lists. 22,835 distinct original names; 22,816 distinct normalized names. 50 original names appear in more than one source (e.g. JavaScript) — **not merged**. Occupation is filled on 6,139 skill rows (O*NET tools unique to one occupation); no skill name has conflicting occupations.

O*NET 1,016 occupations vs ESCO 2,942. The two taxonomies were not joined.

**Compatibility**

![Field coverage](phase2_figures/08_field_coverage.png)

![Skill token overlap](phase2_figures/08_skill_token_overlap.png)

Naive token overlap of *structured* skill fields: 187 job tokens ∩ 1,059 resume tokens = **92 shared**. Only 32 job tokens and 78 resume tokens sit in the 22,816-name taxonomy. Matching cannot rely on `skills_required` alone.

## 3. Missing values and duplicates

Jobs missing (percent): education_required 100; skills_preferred 99.5; responsibilities 98.7; qualifications 98.7; employment_type 92.6; country 92.5; location 91.0; salary 90.5; skills_required 11.6; experience_required 10.7; date_posted 3.1; company_name 0.7; job_title ~0 (1 null). Description 0.

Resumes missing: institution 100; certifications 100; projects 69.3; education 60; degree 60; skills 0.02 (one row).

Duplicate job_ids: 0. Duplicate resume_ids: 0. Duplicate resume_text: 0. Rows sharing title+company with another job: 2,562 (different full text — kept). Skill source+name duplicates: 0.

## 4. Text quality

Jobs: 21 descriptions contain HTML; 1,880 have heavy whitespace; 10 control characters; 5 replacement characters; 2,211 contain URLs; 11 email-like and 48 phone-like patterns (counts only). One row (`JOB005542`) had a blank title and an extraction-error boilerplate description.

Resumes: 4 HTML (real only); 125 heavy whitespace; 2 control characters; 38 URL-like; **0 email-like and 0 phone-like** after Phase 1 screening. Residual names can still exist in Djinni CVs; this audit does not print CV bodies.

No encoding disaster. A handful of jobs are HTML-ish careers-page dumps.

## 5. Privacy

- No resume body text, emails, or phone numbers are printed in the notebooks or this report.
- Synthetic rows stay labeled `SYNTHETIC`.
- Djinni CVs remain “anonymized real” with residual-name risk. Review before any public demo.
- Email-like strings in job descriptions were replaced with `[EMAIL]` only in the Phase 2 **copy**.

## 6. Job–resume compatibility

| Pair | Usable as structured features? |
|---|---|
| resume_text vs job_description | **Yes** — both 100% filled; primary NLP surface |
| job_titles vs job_title | **Yes** |
| skills vs skills_required | **Partial** — jobs are usually one keyword |
| experience vs experience_required | **Weak** — different encodings |
| education vs education_required | **No** — jobs 100% empty |
| institution, certifications | **No** — empty |
| location / country / salary | Job-only, and sparse |

Do not invent education or location to “fix” this.

## 7. Cleaning that was justified

Copies only, under `data/processed/phase2/`. Raw and `*_master.csv` unchanged.

| Action | Jobs | Resumes | Skills / occupations |
|---|---|---|---|
| Rows in | 48,000 | 5,000 | — |
| Rows out | 47,999 | 5,000 | no copy |
| Removed | 1 (`JOB005542`: blank title + extraction-error boilerplate) | 0 | — |
| Modified | Strip HTML, collapse whitespace, strip control chars, redact email-like as `[EMAIL]` on text fields | Same text hygiene | No justified row-level change; similar skill names not merged |

Log: `data/processed/phase2/cleaning_log.csv`  
Summary: `data/processed/phase2/cleaning_summary.json`

Not done (would be unjustified): filling country for Djinni; merging Python/python rows; dropping jobs for missing salary; OCR.

## 8. Limitations

- Djinni geography is unknown.
- Title groups are keyword heuristics; half the jobs are `other`.
- Structured skills are too coarse for a skill-gap product.
- Synthetic resumes must not be treated as people.
- Official ESCO occupation–skill JSON is in raw (171 MB) and not joined.
- Kaggle corpora still absent (no CLI token on this MacBook).

## 9. NLP readiness

**Ready now:** text-to-text matching on job description vs resume_text; title similarity; source-aware splits (real vs synthetic).

**Not ready as columns:** education match, location match, salary match, fine-grained skill match.

**Before a recommender:** extract skills from job descriptions against ESCO/O*NET with a logged normalization policy; parse years of experience from both texts; keep synthetic CVs out of “real candidate” metrics.

## 10. Next phase

Skill extraction and experience parsing — still no ranking model until those features exist and are documented.
