# Phase 1 dataset report

Generated 6 December 2026, Asia/Calcutta, on this MacBook. Honest counts. No fabricated records.

## 1. Discovery

Public sources searched: Kaggle, Hugging Face, O*NET Resource Center, ESCO (European Commission), GitHub open data, government open occupational taxonomies.

**Downloaded and used**

- Djinni English jobs (Hugging Face `lang-uk/recruitment-dataset-job-descriptions-english`, MIT) — 141,897 full-text IT job descriptions.
- Djinni English anonymized CVs (`lang-uk/recruitment-dataset-candidate-profiles-english`, MIT) — 210,250 profiles; 3,000 used in the resume master after PII regex screening.
- Employer ATS jobs with salaries (`minmaxxxer/job-postings-with-salaries`, research-use compilation) — 4,442 postings, full descriptions, locations, pay.
- `ranaatef/job-descriptions` — 853 full descriptions.
- `priyaagarwal19/Jobs-tabular-dataset` **original** split only — 391 listings (Apache-2.0). The GAN-augmented split was not used.
- `michaelozon/candidate-matching-synthetic` — 2,500 synthetic jobs and 10,000 synthetic resumes, MIT, **labeled synthetic**.
- ESCO v1.2.1 English `skills_en.csv` and `skillsHierarchy_en.csv` from the GitHub mirror `JakubJagielski/esco-graph-explorer` (official portal is email-gated).
- ESCO English occupations (`occupations_en.csv`, 2,942 occupations) and occupation–skill JSON from `maudgrol/Data_driven_skills_taxonomy`.
- O*NET 31.0 CSV database (official, CC BY 4.0), August 2026 release.

**Discovered but not downloaded**

- Kaggle corpora (LinkedIn job postings, Dice/Naukri dumps, Snehaan Bhawal resume CSV, and similar): **Kaggle CLI missing, no `~/.kaggle/kaggle.json`**. See §8.
- Official ESCO portal zip (occupations + occupationSkillRelations in one pack): requires email after a privacy statement.
- `cnamuangtoun/resume-job-description-fit`: likely real resumes with names. Spec says flag PII and do not use until reviewed — not downloaded.
- `Yigit-Karaman/open-jobs-daily` (~9.8M jobs, 24.8 GB): too large for 30 GB free disk.
- Djinni Ukrainian splits: out of English-first scope.
- `danieldux/ESCO` parquet path 404; Nesta mapping-career-causeways occupations path 404.

Nothing was scraped from LinkedIn, Naukri, or Indeed. No robots.txt bypass. No fabricated rows.

## 2. Downloads

All successful files sit under `data/raw/` or `data/external/`. Originals were not edited. A copy of selected O*NET tables was **copied** (not moved) into `data/raw/{skills,occupations,education}`.

Download log: `data/dataset_documentation/download_log.txt`.

Disk at start: 30 GB free. Largest files: Djinni CVs parquet 226 MB, Djinni jobs parquet 139 MB, ESCO occupation–skill JSON 164 MB, O*NET zip 15 MB.

## 3. Failures

| Attempt | Reason |
|---|---|
| Kaggle CLI datasets | `kaggle` was not installed; no API token file on disk |
| ESCO official portal package | Email registration required; not performed |
| `nestauk/mapping-career-causeways` occupations CSV | HTTP 404 |
| `danieldux/ESCO` parquet | HTTP 404 (wrong path) |
| O*NET license HTML page `license/database.html` | HTTP 404; license is in the zip `Read Me.txt` (CC BY 4.0) and `https://www.onetcenter.org/license_db.html` |
| `cnamuangtoun/resume-job-description-fit` | Skipped for PII risk |
| `open-jobs-daily` | Skipped for size |

## 4. Totals (honest)

### Jobs

| Stage | Rows |
|---|---|
| Mapped from all job sources (interim) | 150,083 |
| Exact duplicates dropped (title+company+description hash) | 2,360 |
| Near-duplicates logged and **kept** | 88 |
| Short descriptions (&lt; 80 chars) excluded from master | 20 |
| Usable after dedup + length | 147,703 |
| Djinni usable before master sample | 141,895 |
| **jobs_master.csv** | **48,000** unique IDs |

`jobs_master` composition:

- Djinni English IT jobs: 42,192 (stratified sample of Primary Keyword so the master stays inside the 10k–50k target)
- minmaxxxer ATS + salary: 4,346
- ranaatef: 843
- priya original: 379
- synthetic jobs: 240 (2,500 raw; most collapsed under exact-hash because the generator reused templates)

The **full** 150,083 mapped rows remain in `data/interim/all_jobs_combined.csv`. The unused Djinni rows are still in the original parquet.

Every master job has non-empty `job_description`. `education_required` is entirely null — no source provided it, so it was not invented. Location/country/salary are dense only on minmaxxxer.

### Resumes

| Stage | Rows |
|---|---|
| Djinni English CVs (raw) | 210,250 |
| Usable NLP text (≥ 120 chars) | 208,570 |
| Regex email/phone flagged (excluded) | 143 |
| Djinni stratified sample in master | 3,000 |
| Synthetic stratified sample in master | 2,000 |
| **resumes_master.csv** | **5,000** unique IDs |

Sources are explicit in the `source` column:

- `ANONYMIZED REAL — Djinni ...`
- `SYNTHETIC — LLM-generated, not real people ...`

No PDF resume collection was downloaded, so there is no extractable-vs-scanned PDF count. No OCR was run.

### Skills

**skills_master.csv: 22,885 unique skill_id rows.** Original names preserved. Related skills were not merged. The same string from two sources is two rows.

| Source | Rows |
|---|---|
| ESCO v1.2.1 preferred labels | 13,939 |
| O*NET 31.0 software / technology workplace examples | 8,753 |
| Synthetic skill strings (73 unique; labeled not official) | 73 |
| O*NET abilities | 52 |
| O*NET knowledge | 33 |
| O*NET transferable skills | 25 |
| O*NET essential skills | 10 |

### Occupations

- O*NET `occupation_data.csv`: **1,016** occupations
- ESCO occupations English: **2,942** unique URIs
- O*NET also includes job titles, sample reported titles, tasks, work activities, education, training and experience (copied into raw)

## 5. Quality and duplicates

- Combined CSVs open in pandas.
- `job_id`, `resume_id`, `skill_id` are unique and non-null.
- Source / `source_dataset` preserved on every job and resume row.
- Exact job duplicates: 2,360 dropped. Near-duplicates (same title+company+first 400 description chars, different full text): 88 logged in `duplicate_decisions.csv` and kept.
- Resume exact-text duplicates in the 5,000-row master: 0.
- One job title is null in the master (1/48,000). One Djinni-derived resume has a null `skills` (primary keyword). Not filled in.

## 6. Missing values (jobs_master)

High missingness is expected and documented, not hidden:

- `education_required`: 48,000 / 48,000 null
- `skills_preferred`: 47,760 null (only synthetic jobs populate it)
- `responsibilities` / `qualifications`: mostly null except priya original + synthetic
- `location` / `country` / `salary`: mostly null except minmaxxxer
- `job_description`: 0 null

Djinni has no location field. Country was **not** set to Ukraine.

## 7. Licensing and privacy

- Djinni: MIT research corpus of anonymized profiles. Paper (Drushchak & Romanyshyn, UNLP 2024) reports extra PII stripping and residual protected-attribute / name mentions. Treat as **review-before-publish**.
- Synthetic data: clearly labeled; never presented as real.
- O*NET 31.0: CC BY 4.0, USDOL/ETA.
- ESCO: CC BY 4.0, European Commission. Mirror used because the portal emails a download link.
- minmaxxxer: posting text is employer-owned; compilation is research-use; do not republish as a job board.
- ranaatef license is **not clearly stated** on the dataset card; treat as research-only until confirmed.
- No credential files exist in the project.

## 8. Manual actions for Asmit (Kaggle)

Kaggle was not used. No tokens were requested. To add Kaggle corpora later, on this MacBook:

1. Open https://www.kaggle.com/settings while logged in as Asmit.
2. Create an API token. Kaggle writes `kaggle.json`.
3. Place it at `~/.kaggle/kaggle.json` and run `chmod 600 ~/.kaggle/kaggle.json`.
4. From this project: `cd /Users/divyanshu/MCL135/job-recommendation-system && source .venv/bin/activate`.
5. Confirm: `kaggle --version`.
6. Example downloads (review licenses and PII before combining):
   - `kaggle datasets download -d arshkon/linkedin-job-postings -p data/raw/jobs`
   - `kaggle datasets download -d snehaanbhawal/resume-dataset -p data/raw/resumes`
7. Do not commit `kaggle.json`. Re-run `src/build_master_datasets.py` only after mapping new files.

Optional: official ESCO pack — https://esco.ec.europa.eu/en/use-esco/download — accept the statement, enter Asmit’s email, download v1.2.1 English CSV classification, then replace the GitHub mirror.

## 9. What is ready for the next phase

Ready:

- 48,000 unique full-text jobs (mostly tech) with source attribution
- 5,000 usable resume texts (3,000 anonymized real + 2,000 synthetic)
- 22,885 skill rows from ESCO + O*NET + a tiny synthetic tool list
- O*NET and ESCO occupation tables
- EDA notebooks
- Inventory and this report

Not ready / next-phase work:

- PDF parsing (no PDF resume dump was in the public set)
- Skill extraction from free text (Phase 1 does not merge or normalize beyond a lowercase copy)
- Job–resume matching models
- Filling location for Djinni (would be invented)
- Privacy review of residual names in Djinni CVs before any public-facing app
- Official ESCO occupation–skill relation table (JSON is in raw; not joined)

## 10. Important paths

Project root: `/Users/divyanshu/MCL135/job-recommendation-system`

See the coordinator handoff for the full file list.
