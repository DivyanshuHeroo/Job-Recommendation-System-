#!/usr/bin/env python3
"""Phase 1: validate downloaded files, map to common schemas, combine, and write masters.

Originals in data/raw and data/external are never modified.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
DOCS = ROOT / "data" / "dataset_documentation"
IST = timezone(pd.Timedelta(hours=5, minutes=30).to_pytimedelta())

JOB_COLS = [
    "job_id",
    "job_title",
    "company_name",
    "location",
    "country",
    "employment_type",
    "experience_required",
    "education_required",
    "skills_required",
    "skills_preferred",
    "job_description",
    "responsibilities",
    "qualifications",
    "salary",
    "source",
    "source_dataset",
    "source_url",
    "date_posted",
]
RESUME_COLS = [
    "resume_id",
    "education",
    "degree",
    "institution",
    "skills",
    "experience",
    "projects",
    "certifications",
    "job_titles",
    "resume_text",
    "source",
    "source_dataset",
]
SKILL_COLS = [
    "skill_id",
    "skill_name",
    "normalized_skill_name",
    "alternative_names",
    "skill_category",
    "occupation",
    "source",
    "source_definition",
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?:(?:\+|00)\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}"
)
MIN_DESC_CHARS = 80
MIN_RESUME_CHARS = 120
NEAR_PREFIX = 400


def now_ist() -> str:
    return datetime.now(timezone.utc).astimezone(
        timezone(pd.Timedelta("5.5h").to_pytimedelta())
    ).strftime("%Y-%m-%d %H:%M %Z")


def clean_text(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (list, tuple)):
        parts = [clean_text(v) for v in value]
        parts = [p for p in parts if p]
        return " | ".join(parts) if parts else None
    text = str(value).replace("\x00", " ").strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>"}:
        return None
    return text


def join_salary(row: pd.Series) -> str | None:
    text = clean_text(row.get("salary_text"))
    if text:
        return text
    lo = row.get("salary_min")
    hi = row.get("salary_max")
    cur = clean_text(row.get("salary_currency"))
    period = clean_text(row.get("salary_period"))
    if pd.isna(lo) and pd.isna(hi):
        return None
    bits = []
    if not pd.isna(lo) and not pd.isna(hi):
        bits.append(f"{lo}-{hi}")
    elif not pd.isna(lo):
        bits.append(str(lo))
    elif not pd.isna(hi):
        bits.append(str(hi))
    if cur:
        bits.append(cur)
    if period:
        bits.append(f"per {period}")
    return " ".join(bits) if bits else None


def file_info(path: Path) -> dict:
    info = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "readable": False,
        "rows": None,
        "columns": None,
        "dtypes": None,
        "missing": None,
        "duplicate_rows": None,
        "empty_text_field": None,
        "encoding_ok": True,
        "error": None,
    }
    if not path.exists():
        info["error"] = "missing"
        return info
    try:
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
        elif path.suffix == ".csv":
            df = pd.read_csv(path, dtype=str, low_memory=False)
        elif path.suffix == ".json":
            if path.stat().st_size > 20_000_000:
                head = path.read_text(encoding="utf-8", errors="replace")[:200]
                if head.startswith("version https://git-lfs"):
                    info["error"] = "git-lfs pointer, not actual data"
                    return info
                info["readable"] = True
                info["rows"] = None
                info["columns"] = ["large_json_not_fully_parsed"]
                info["error"] = None
                return info
            raw = path.read_text(encoding="utf-8", errors="replace")
            if raw.startswith("version https://git-lfs"):
                info["error"] = "git-lfs pointer, not actual data"
                return info
            obj = json.loads(raw)
            if isinstance(obj, list):
                df = pd.DataFrame(obj)
            elif isinstance(obj, dict):
                info["readable"] = True
                info["rows"] = len(obj)
                info["columns"] = ["json_object_keys"]
                return info
            else:
                info["error"] = f"unexpected json type {type(obj)}"
                return info
        else:
            info["error"] = f"unhandled suffix {path.suffix}"
            return info
        info["readable"] = True
        info["rows"] = int(len(df))
        info["columns"] = list(map(str, df.columns))
        info["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
        info["missing"] = {c: int(df[c].isna().sum()) for c in df.columns}
        info["duplicate_rows"] = int(df.duplicated().sum())
    except Exception as exc:  # noqa: BLE001 — validation must record any failure
        info["error"] = repr(exc)
        info["encoding_ok"] = False
    return info


def empty_job_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in JOB_COLS})


def empty_resume_frame() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in RESUME_COLS})


def map_djinni_jobs() -> pd.DataFrame:
    path = RAW / "jobs" / "languk_djinni_jobs_en.parquet"
    df = pd.read_parquet(path)
    out = pd.DataFrame(
        {
            "job_title": df["Position"].map(clean_text),
            "company_name": df["Company Name"].map(clean_text),
            "location": None,
            "country": None,
            "employment_type": None,
            "experience_required": df["Exp Years"].map(clean_text),
            "education_required": None,
            "skills_required": df["Primary Keyword"].map(clean_text),
            "skills_preferred": None,
            "job_description": df["Long Description"].map(clean_text),
            "responsibilities": None,
            "qualifications": None,
            "salary": None,
            "source": "Djinni IT job platform (public research corpus)",
            "source_dataset": "lang-uk/recruitment-dataset-job-descriptions-english",
            "source_url": "https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english",
            "date_posted": df["Published"].map(clean_text),
            "_orig_id": df["id"].map(clean_text),
        }
    )
    return out


def map_salary_jobs() -> pd.DataFrame:
    path = RAW / "jobs" / "minmaxxxer_job_postings_with_salaries.parquet"
    df = pd.read_parquet(path)
    out = pd.DataFrame(
        {
            "job_title": df["title"].map(clean_text),
            "company_name": df["company"].map(clean_text),
            "location": df["location"].map(clean_text),
            "country": df["country_code"].map(clean_text),
            "employment_type": df.apply(
                lambda r: " | ".join(
                    p
                    for p in [
                        clean_text(r.get("employment_type")),
                        clean_text(r.get("workplace_type")),
                    ]
                    if p
                )
                or None,
                axis=1,
            ),
            "experience_required": df["seniority"].map(clean_text),
            "education_required": None,
            "skills_required": None,
            "skills_preferred": None,
            "job_description": df["description"].map(clean_text),
            "responsibilities": None,
            "qualifications": None,
            "salary": df.apply(join_salary, axis=1),
            "source": "Employer ATS career sites compiled by minmaxxxer",
            "source_dataset": "minmaxxxer/job-postings-with-salaries",
            "source_url": df["url"].map(clean_text),
            "date_posted": df["posted_at"].map(clean_text),
            "_orig_id": df["job_id"].map(clean_text),
        }
    )
    return out


def map_ranaatef_jobs() -> pd.DataFrame:
    path = RAW / "jobs" / "ranaatef_job_descriptions.csv"
    df = pd.read_csv(path, dtype=str, low_memory=False)
    out = pd.DataFrame(
        {
            "job_title": df["position_title"].map(clean_text),
            "company_name": df["company_name"].map(clean_text),
            "location": None,
            "country": None,
            "employment_type": None,
            "experience_required": None,
            "education_required": None,
            "skills_required": None,
            "skills_preferred": None,
            "job_description": df["job_description"].map(clean_text),
            "responsibilities": None,
            "qualifications": None,
            "salary": None,
            "source": "Hugging Face ranaatef/job-descriptions",
            "source_dataset": "ranaatef/job-descriptions",
            "source_url": "https://huggingface.co/datasets/ranaatef/job-descriptions",
            "date_posted": None,
            "_orig_id": None,
        }
    )
    return out


def map_priya_jobs() -> pd.DataFrame:
    path = RAW / "jobs" / "priyaagarwal_jobs_original.parquet"
    df = pd.read_parquet(path)
    out = pd.DataFrame(
        {
            "job_title": df["Job title"].map(clean_text),
            "company_name": df["Company"].map(clean_text),
            "location": None,
            "country": None,
            "employment_type": df["Job Type"].map(clean_text),
            "experience_required": None,
            "education_required": None,
            "skills_required": None,
            "skills_preferred": None,
            "job_description": df["Description"].map(clean_text),
            "responsibilities": df["Duties"].map(clean_text),
            "qualifications": df["qualifications"].map(clean_text),
            "salary": df["Pay"].map(clean_text),
            "source": "Hugging Face priyaagarwal19/Jobs-tabular-dataset (original split only)",
            "source_dataset": "priyaagarwal19/Jobs-tabular-dataset:original",
            "source_url": "https://huggingface.co/datasets/priyaagarwal19/Jobs-tabular-dataset",
            "date_posted": None,
            "_orig_id": None,
        }
    )
    return out


def map_synthetic_jobs() -> pd.DataFrame:
    path = RAW / "jobs" / "michaelozon_synthetic_jobs.parquet"
    df = pd.read_parquet(path)

    def combined_description(row) -> str | None:
        parts = [
            clean_text(row.get("description")),
            clean_text(row.get("responsibilities")),
            clean_text(row.get("requirements")),
        ]
        parts = [p for p in parts if p]
        return "\n".join(parts) if parts else None

    out = pd.DataFrame(
        {
            "job_title": df["job_title"].map(clean_text),
            "company_name": None,
            "location": None,
            "country": None,
            "employment_type": None,
            "experience_required": df["seniority"].map(clean_text),
            "education_required": None,
            "skills_required": df["must_have_skills"].map(clean_text),
            "skills_preferred": df["nice_to_have_skills"].map(clean_text),
            "job_description": df.apply(combined_description, axis=1),
            "responsibilities": df["responsibilities"].map(clean_text),
            "qualifications": df["requirements"].map(clean_text),
            "salary": None,
            "source": "SYNTHETIC — LLM-generated, not real job postings (michaelozon/candidate-matching-synthetic)",
            "source_dataset": "michaelozon/candidate-matching-synthetic:jobs",
            "source_url": "https://huggingface.co/datasets/michaelozon/candidate-matching-synthetic",
            "date_posted": None,
            "_orig_id": df["job_id"].map(clean_text),
        }
    )
    return out


def desc_len(series: pd.Series) -> pd.Series:
    return series.fillna("").map(lambda x: len(str(x).strip()) if x is not None else 0)


def assign_job_ids(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["job_id"] = [f"JOB{i:06d}" for i in range(1, len(df) + 1)]
    return df[JOB_COLS]


def _norm_key_part(value, limit: int | None = None) -> str:
    text = clean_text(value) or ""
    if limit is not None:
        text = text[:limit]
    return text.casefold().strip()


def exact_key(row: pd.Series) -> str:
    blob = "|".join(
        [
            _norm_key_part(row.get("job_title")),
            _norm_key_part(row.get("company_name")),
            _norm_key_part(row.get("job_description"), 2000),
        ]
    )
    return hashlib.sha256(blob.encode("utf-8", errors="replace")).hexdigest()


def near_key(row: pd.Series) -> str:
    return "|".join(
        [
            _norm_key_part(row.get("job_title")),
            _norm_key_part(row.get("company_name")),
            _norm_key_part(row.get("job_description"), NEAR_PREFIX),
        ]
    )


def has_pii(text: str | None) -> bool:
    if not text:
        return False
    if EMAIL_RE.search(text):
        return True
    # Require a digit run long enough to look like a phone, not years like 2020
    phones = PHONE_RE.findall(text)
    for p in phones:
        digits = re.sub(r"\D", "", p)
        if len(digits) >= 10:
            return True
    return False


def stratified_sample(df: pd.DataFrame, col: str, n: int, seed: int = 42) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    if col not in df.columns:
        return df.sample(n=n, random_state=seed)
    work = df.copy()
    work["_stratum"] = work[col].fillna("_missing_").astype(str)
    groups = work["_stratum"].value_counts()
    alloc = (groups / groups.sum() * n).round().astype(int)
    # Fix rounding so we get exactly n
    while alloc.sum() > n:
        alloc[alloc.idxmax()] -= 1
    while alloc.sum() < n:
        alloc[alloc.idxmax()] += 1
    parts = []
    rng = pd.Series(range(len(work)), index=work.index)
    for stratum, k in alloc.items():
        sub = work[work["_stratum"] == stratum]
        k = min(int(k), len(sub))
        if k <= 0:
            continue
        parts.append(sub.sample(n=k, random_state=seed))
    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) < n:
        leftover = work.drop(index=sampled.index, errors="ignore")
        need = n - len(sampled)
        if len(leftover) and need > 0:
            sampled = pd.concat(
                [sampled, leftover.sample(n=min(need, len(leftover)), random_state=seed)],
                ignore_index=True,
            )
    return sampled.drop(columns=["_stratum"], errors="ignore").head(n)


def map_djinni_resumes(n: int = 3000) -> tuple[pd.DataFrame, dict]:
    path = RAW / "resumes" / "languk_djinni_cvs_en.parquet"
    df = pd.read_parquet(
        path,
        columns=[
            "Position",
            "Moreinfo",
            "Looking For",
            "Highlights",
            "Primary Keyword",
            "Experience Years",
            "CV",
            "id",
        ],
    )
    stats = {
        "raw_rows": int(len(df)),
        "empty_cv": int(df["CV"].isna().sum()),
    }
    df["resume_text"] = df["CV"].map(clean_text)
    df = df[desc_len(df["resume_text"]) >= MIN_RESUME_CHARS].copy()
    stats["usable_text"] = int(len(df))
    pii_mask = df["resume_text"].map(has_pii)
    stats["pii_regex_flagged"] = int(pii_mask.sum())
    clean = df.loc[~pii_mask].copy()
    stats["after_pii_filter"] = int(len(clean))
    sampled = stratified_sample(clean, "Primary Keyword", n, seed=42)
    stats["sampled"] = int(len(sampled))
    out = pd.DataFrame(
        {
            "education": None,
            "degree": None,
            "institution": None,
            "skills": sampled["Primary Keyword"].map(clean_text),
            "experience": sampled["Experience Years"].map(
                lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
            ),
            "projects": sampled["Highlights"].map(clean_text),
            "certifications": None,
            "job_titles": sampled["Position"].map(clean_text),
            "resume_text": sampled["resume_text"],
            "source": "ANONYMIZED REAL — Djinni candidate profiles (PII-screened sample; residual names possible)",
            "source_dataset": "lang-uk/recruitment-dataset-candidate-profiles-english",
        }
    )
    return out, stats


def map_synthetic_resumes(n: int = 2000) -> pd.DataFrame:
    path = RAW / "resumes" / "michaelozon_synthetic_resumes.parquet"
    df = pd.read_parquet(path)
    sampled = stratified_sample(df, "role", n, seed=42)
    text_parts = []
    for _, row in sampled.iterrows():
        bits = [
            clean_text(row.get("summary")),
            "Role: " + (clean_text(row.get("role")) or ""),
            "Seniority: " + (clean_text(row.get("seniority")) or ""),
            "Education: " + (clean_text(row.get("education")) or ""),
            "Skills: " + (clean_text(row.get("skills")) or ""),
            "Experience: " + (clean_text(row.get("experience_bullets")) or ""),
        ]
        text_parts.append("\n".join(b for b in bits if b))
    out = pd.DataFrame(
        {
            "education": sampled["education"].map(clean_text),
            "degree": sampled["education"].map(clean_text),
            "institution": None,
            "skills": sampled["skills"].map(clean_text),
            "experience": sampled.apply(
                lambda r: " | ".join(
                    p
                    for p in [
                        clean_text(r.get("seniority")),
                        (str(int(r["years_experience"])) + " years")
                        if pd.notna(r.get("years_experience"))
                        else None,
                        clean_text(r.get("experience_bullets")),
                    ]
                    if p
                )
                or None,
                axis=1,
            ),
            "projects": None,
            "certifications": None,
            "job_titles": sampled["role"].map(clean_text),
            "resume_text": text_parts,
            "source": "SYNTHETIC — LLM-generated, not real people (michaelozon/candidate-matching-synthetic)",
            "source_dataset": "michaelozon/candidate-matching-synthetic:resumes",
        }
    )
    return out


def build_skills() -> pd.DataFrame:
    rows: list[dict] = []

    esco = pd.read_csv(RAW / "skills" / "esco_v1.2.1_skills_en.csv", dtype=str, low_memory=False)
    for _, r in esco.iterrows():
        name = clean_text(r.get("preferredLabel"))
        if not name:
            continue
        alt = clean_text(r.get("altLabels"))
        if alt:
            alt = " | ".join(a.strip() for a in alt.split("\n") if a.strip())
        definition = clean_text(r.get("definition")) or clean_text(r.get("description"))
        rows.append(
            {
                "skill_name": name,
                "normalized_skill_name": name.casefold().strip(),
                "alternative_names": alt,
                "skill_category": clean_text(r.get("skillType")),
                "occupation": None,
                "source": "ESCO v1.2.1 (community GitHub mirror of official English CSV)",
                "source_definition": definition,
            }
        )

    sw = pd.read_csv(RAW / "skills" / "onet_software_skills.csv", dtype=str, low_memory=False)
    sw_unique = (
        sw.groupby("Workplace Example", dropna=True)
        .agg(
            category=("Element Name", "first"),
            occupation=("Title", "first"),
            n=("Title", "nunique"),
        )
        .reset_index()
    )
    for _, r in sw_unique.iterrows():
        name = clean_text(r.get("Workplace Example"))
        if not name:
            continue
        occ = clean_text(r.get("occupation")) if int(r["n"]) == 1 else None
        rows.append(
            {
                "skill_name": name,
                "normalized_skill_name": name.casefold().strip(),
                "alternative_names": None,
                "skill_category": clean_text(r.get("category")) or "O*NET software / technology",
                "occupation": occ,
                "source": "O*NET 31.0 software_skills.csv",
                "source_definition": "O*NET workplace example of a technology skill (original name preserved)",
            }
        )

    for table, category in [
        (RAW / "skills" / "onet_essential_skills.csv", "O*NET essential skill"),
        (RAW / "skills" / "onet_transferable_skills.csv", "O*NET transferable skill"),
        (RAW / "skills" / "onet_knowledge.csv", "O*NET knowledge"),
        (RAW / "skills" / "onet_abilities.csv", "O*NET ability"),
    ]:
        if not table.exists():
            continue
        tdf = pd.read_csv(table, dtype=str, low_memory=False)
        names = tdf["Element Name"].dropna().drop_duplicates()
        for name in names:
            name = clean_text(name)
            if not name:
                continue
            rows.append(
                {
                    "skill_name": name,
                    "normalized_skill_name": name.casefold().strip(),
                    "alternative_names": None,
                    "skill_category": category,
                    "occupation": None,
                    "source": f"O*NET 31.0 {table.name}",
                    "source_definition": "O*NET content-model element (original name preserved; not merged with related terms)",
                }
            )

    syn_path = RAW / "resumes" / "michaelozon_synthetic_resumes.parquet"
    syn = pd.read_parquet(syn_path)
    skill_set: set[str] = set()
    for cell in syn["skills"]:
        values: list = []
        if isinstance(cell, (list, tuple)):
            values = list(cell)
        elif hasattr(cell, "tolist"):
            values = list(cell.tolist())
        else:
            t = clean_text(cell)
            values = [p.strip() for p in re.split(r"[|,;]", t)] if t else []
        for s in values:
            t = clean_text(s)
            if t:
                skill_set.add(t)
    for name in sorted(skill_set):
        rows.append(
            {
                "skill_name": name,
                "normalized_skill_name": name.casefold().strip(),
                "alternative_names": None,
                "skill_category": "tech / tooling (from synthetic resume corpus, original strings)",
                "occupation": None,
                "source": "SYNTHETIC skill strings from michaelozon/candidate-matching-synthetic (not an official taxonomy)",
                "source_definition": None,
            }
        )

    skills = pd.DataFrame(rows)
    # Do not merge related skills. Keep one row per (source, original skill_name).
    skills = skills.drop_duplicates(subset=["source", "skill_name"], keep="first")
    skills.insert(0, "skill_id", [f"SKL{i:06d}" for i in range(1, len(skills) + 1)])
    return skills[SKILL_COLS]


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    stats: dict = {"generated_at": now_ist(), "timezone": "Asia/Calcutta"}

    validate_targets = [
        RAW / "jobs" / "languk_djinni_jobs_en.parquet",
        RAW / "jobs" / "minmaxxxer_job_postings_with_salaries.parquet",
        RAW / "jobs" / "ranaatef_job_descriptions.csv",
        RAW / "jobs" / "priyaagarwal_jobs_original.parquet",
        RAW / "jobs" / "michaelozon_synthetic_jobs.parquet",
        RAW / "resumes" / "languk_djinni_cvs_en.parquet",
        RAW / "resumes" / "michaelozon_synthetic_resumes.parquet",
        RAW / "skills" / "esco_v1.2.1_skills_en.csv",
        RAW / "skills" / "esco_v1.2.1_skillsHierarchy_en.csv",
        RAW / "skills" / "onet_software_skills.csv",
        RAW / "skills" / "onet_essential_skills.csv",
        RAW / "skills" / "onet_knowledge.csv",
        RAW / "skills" / "onet_abilities.csv",
        RAW / "occupations" / "esco_maudgrol_occupations_en.csv",
        RAW / "occupations" / "onet_occupation_data.csv",
        RAW / "education" / "onet_education.csv",
    ]
    esco_json = RAW / "occupations" / "esco_maudgrol_ESCO_occup_skills.json"
    if esco_json.exists():
        validate_targets.append(esco_json)

    validations = {str(p): file_info(p) for p in validate_targets}
    (DOCS / "validation_details.json").write_text(
        json.dumps(validations, indent=2), encoding="utf-8"
    )

    job_frames = [
        ("djinni", map_djinni_jobs()),
        ("minmaxxxer", map_salary_jobs()),
        ("ranaatef", map_ranaatef_jobs()),
        ("priya_original", map_priya_jobs()),
        ("synthetic_jobs", map_synthetic_jobs()),
    ]
    all_jobs = pd.concat([f for _, f in job_frames], ignore_index=True)
    stats["jobs_by_source_mapped"] = {k: int(len(v)) for k, v in job_frames}

    all_jobs["_desc_len"] = desc_len(all_jobs["job_description"])
    all_jobs["_exact"] = all_jobs.apply(exact_key, axis=1)
    all_jobs["_near"] = all_jobs.apply(near_key, axis=1)

    exact_dup_mask = all_jobs.duplicated(subset=["_exact"], keep="first")
    near_dup_mask = (~exact_dup_mask) & all_jobs.duplicated(subset=["_near"], keep="first")
    stats["jobs_exact_duplicates_dropped"] = int(exact_dup_mask.sum())
    stats["jobs_near_duplicates_logged_kept"] = int(near_dup_mask.sum())

    flagged = exact_dup_mask | near_dup_mask
    dup_log = all_jobs.loc[flagged, ["job_title", "company_name", "source_dataset", "_exact", "_near"]].copy()
    dup_log["decision"] = "drop_exact"
    dup_log.loc[near_dup_mask.reindex(dup_log.index).fillna(False), "decision"] = (
        "keep_near_conservative"
    )
    dup_log.to_csv(DOCS / "duplicate_decisions.csv", index=False)

    interim_jobs = all_jobs.drop(columns=["_desc_len", "_exact", "_near"]).copy()
    # Interim keeps mapped rows including short descriptions and exact dups, with temp ids
    interim_jobs.insert(0, "job_id", [f"INTJ{i:06d}" for i in range(1, len(interim_jobs) + 1)])
    interim_jobs = interim_jobs[JOB_COLS]
    interim_jobs.to_csv(INTERIM / "all_jobs_combined.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    stats["interim_jobs_rows"] = int(len(interim_jobs))

    usable = all_jobs.loc[~exact_dup_mask].copy()
    empty_desc = usable["_desc_len"] < MIN_DESC_CHARS
    stats["jobs_empty_or_short_description_excluded"] = int(empty_desc.sum())
    usable = usable.loc[~empty_desc].copy()
    stats["jobs_usable_after_dedup_and_length"] = int(len(usable))
    # Target 10k–50k in the processed master. Keep every non-Djinni usable row;
    # stratified-sample Djinni so the master stays inside the spec range.
    # Full mapped corpus remains in data/interim/all_jobs_combined.csv.
    djinni_mask = usable["source_dataset"].eq(
        "lang-uk/recruitment-dataset-job-descriptions-english"
    )
    other = usable.loc[~djinni_mask].copy()
    djinni = usable.loc[djinni_mask].copy()
    djinni_cap = max(0, 48000 - len(other))
    stats["djinni_usable_before_master_sample"] = int(len(djinni))
    stats["non_djinni_usable_kept_in_master"] = int(len(other))
    if len(djinni) > djinni_cap:
        djinni = stratified_sample(djinni, "skills_required", djinni_cap, seed=42)
    stats["djinni_rows_in_master"] = int(len(djinni))
    master_jobs = pd.concat([other, djinni], ignore_index=True)
    master_jobs = assign_job_ids(
        master_jobs.drop(columns=["_desc_len", "_exact", "_near", "_orig_id"], errors="ignore")
    )
    master_jobs.to_csv(PROCESSED / "jobs_master.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    stats["jobs_master_rows"] = int(len(master_jobs))
    stats["jobs_master_unique_ids"] = int(master_jobs["job_id"].nunique())
    stats["jobs_master_by_source_dataset"] = master_jobs["source_dataset"].value_counts().to_dict()
    stats["jobs_master_missing"] = {
        c: int(master_jobs[c].isna().sum()) for c in JOB_COLS
    }

    djinni_resumes, djinni_resume_stats = map_djinni_resumes(3000)
    syn_resumes = map_synthetic_resumes(2000)
    stats["djinni_resume_sampling"] = djinni_resume_stats
    stats["synthetic_resumes_sampled"] = int(len(syn_resumes))

    all_resumes = pd.concat([djinni_resumes, syn_resumes], ignore_index=True)
    all_resumes.insert(0, "resume_id", [f"INTR{i:06d}" for i in range(1, len(all_resumes) + 1)])
    all_resumes = all_resumes[RESUME_COLS]
    all_resumes.to_csv(INTERIM / "all_resumes_combined.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    stats["interim_resumes_rows"] = int(len(all_resumes))

    resumes = all_resumes.copy()
    resumes["_text_len"] = desc_len(resumes["resume_text"])
    short = resumes["_text_len"] < MIN_RESUME_CHARS
    stats["resumes_short_text_excluded"] = int(short.sum())
    resumes = resumes.loc[~short].copy()
    # conservative resume exact-dup on full text
    resumes["_hash"] = resumes["resume_text"].fillna("").map(
        lambda t: hashlib.sha256(t.encode("utf-8", errors="replace")).hexdigest()
    )
    resume_exact = resumes.duplicated(subset=["_hash"], keep="first")
    stats["resumes_exact_duplicates_dropped"] = int(resume_exact.sum())
    resumes = resumes.loc[~resume_exact].copy()
    resumes["resume_id"] = [f"RES{i:06d}" for i in range(1, len(resumes) + 1)]
    resumes = resumes[RESUME_COLS]
    resumes.to_csv(PROCESSED / "resumes_master.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    stats["resumes_master_rows"] = int(len(resumes))
    stats["resumes_master_unique_ids"] = int(resumes["resume_id"].nunique())
    stats["resumes_master_by_source"] = resumes["source"].value_counts().to_dict()
    stats["resumes_master_missing"] = {
        c: int(resumes[c].isna().sum()) for c in RESUME_COLS
    }
    stats["resumes_synthetic_count"] = int(
        resumes["source"].str.contains("SYNTHETIC", na=False).sum()
    )
    stats["resumes_anonymized_real_count"] = int(
        resumes["source"].str.contains("ANONYMIZED REAL", na=False).sum()
    )

    skills = build_skills()
    skills.to_csv(PROCESSED / "skills_master.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    stats["skills_master_rows"] = int(len(skills))
    stats["skills_master_unique_ids"] = int(skills["skill_id"].nunique())
    stats["skills_by_source"] = skills["source"].value_counts().to_dict()

    occ = pd.read_csv(RAW / "occupations" / "onet_occupation_data.csv", dtype=str, low_memory=False)
    esco_occ = pd.read_csv(
        RAW / "occupations" / "esco_maudgrol_occupations_en.csv", dtype=str, low_memory=False
    )
    stats["onet_occupations"] = int(len(occ))
    stats["esco_occupations_rows"] = int(len(esco_occ))
    stats["esco_occupations_unique_uri"] = int(esco_occ["conceptUri"].nunique()) if "conceptUri" in esco_occ.columns else None

    (DOCS / "build_stats.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()
