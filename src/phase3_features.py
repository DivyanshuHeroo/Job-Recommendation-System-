#!/usr/bin/env python3
"""Extract skills (ESCO/O*NET lexicon) and years of experience. Does not modify raw files."""
from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd
from flashtext import KeywordProcessor

ROOT = Path(__file__).resolve().parents[1]
JOBS_PATH = ROOT / "data" / "processed" / "phase2" / "jobs_master_clean.csv"
RES_PATH = ROOT / "data" / "processed" / "phase2" / "resumes_master_clean.csv"
SKILLS_PATH = ROOT / "data" / "processed" / "skills_master.csv"
OUT_DIR = ROOT / "data" / "processed" / "phase3"
MODELS = ROOT / "models"

IST = timezone(timedelta(hours=5, minutes=30))
SHORT_WHITELIST = {"c", "c#", "r", "go"}
DROPPED_SHORT = {"j", "xv"}
YEARS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b",
    re.I,
)
JOB_EXP_BUCKET = {
    "no_exp": 0.0,
    "entry": 0.0,
    "internship": 0.0,
    "junior": 1.0,
    "1y": 1.0,
    "2y": 2.0,
    "3y": 3.0,
    "mid": 3.0,
    "5y": 5.0,
    "senior": 5.0,
    "executive": 8.0,
}

POLICY = {
    "version": 1,
    "generated_at": datetime.now(IST).strftime("%Y-%m-%d %H:%M %Z"),
    "do_not_merge_similar_but_distinct_names": True,
    "alias_source": "only taxonomy alternative_names plus normalized_skill_name",
    "normalization_steps": [
        "unicode NFKC",
        "casefold",
        "collapse whitespace",
        "strip leading/trailing punctuation except + # . -",
    ],
    "matching": "flashtext longest-match, word-boundary",
    "min_alias_len": 3,
    "short_whitelist_len_le_2": sorted(SHORT_WHITELIST),
    "dropped_short_noisy": sorted(DROPPED_SHORT),
    "structured_fields_unioned": True,
    "note": "Python and Python (programming) stay distinct if both exist in the taxonomy.",
}


def nfkc_casefold(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_alias(text: str) -> str:
    text = nfkc_casefold(text)
    text = text.strip(" \t.,;:()[]{}\"'")
    return text


def build_keyword_processor(skills: pd.DataFrame) -> tuple[KeywordProcessor, dict]:
    kp = KeywordProcessor(case_sensitive=False)
    alias_to_canonical: dict[str, str] = {}
    skipped_short = 0
    skipped_dup_alias = 0
    added = 0
    for row in skills.itertuples(index=False):
        canonical = str(row.skill_name).strip()
        if not canonical:
            continue
        aliases = {canonical, str(row.normalized_skill_name or "").strip()}
        alts = row.alternative_names
        if pd.notna(alts):
            for part in str(alts).split("|"):
                part = part.strip()
                if part:
                    aliases.add(part)
        for alias in aliases:
            key = normalize_alias(alias)
            if not key:
                continue
            if len(key) <= 2 and key not in SHORT_WHITELIST:
                skipped_short += 1
                continue
            if key in alias_to_canonical and alias_to_canonical[key] != canonical:
                skipped_dup_alias += 1
                continue
            if key not in alias_to_canonical:
                kp.add_keyword(key, canonical)
                alias_to_canonical[key] = canonical
                added += 1
    stats = {
        "taxonomy_rows": int(len(skills)),
        "aliases_added": added,
        "skipped_short": skipped_short,
        "skipped_conflicting_alias_kept_first": skipped_dup_alias,
        "unique_canonical_in_lexicon": len(set(alias_to_canonical.values())),
    }
    return kp, stats


def extract_skills(text: str, kp: KeywordProcessor) -> list[str]:
    if not text:
        return []
    found = kp.extract_keywords(nfkc_casefold(str(text)))
    # preserve order, unique
    seen: set[str] = set()
    out: list[str] = []
    for item in found:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def parse_job_years(value) -> float | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    raw = str(value).strip().casefold()
    if raw in JOB_EXP_BUCKET:
        return JOB_EXP_BUCKET[raw]
    m = YEARS_RE.search(raw)
    if m:
        return float(m.group(1))
    m2 = re.match(r"^(\d+(?:\.\d+)?)y$", raw)
    if m2:
        return float(m2.group(1))
    return None


def parse_resume_years(experience_field, resume_text) -> float | None:
    if experience_field is not None and not (isinstance(experience_field, float) and pd.isna(experience_field)):
        raw = str(experience_field).strip()
        try:
            return float(raw)
        except ValueError:
            m = YEARS_RE.search(raw)
            if m:
                return float(m.group(1))
            mapped = JOB_EXP_BUCKET.get(raw.casefold())
            if mapped is not None:
                return mapped
    if resume_text:
        m = YEARS_RE.search(str(resume_text))
        if m:
            return float(m.group(1))
    return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(JOBS_PATH, low_memory=False)
    res = pd.read_csv(RES_PATH, low_memory=False)
    skills = pd.read_csv(SKILLS_PATH, low_memory=False)
    kp, lex_stats = build_keyword_processor(skills)
    POLICY["lexicon"] = lex_stats

    job_skill_lists = []
    job_years = []
    for row in jobs.itertuples(index=False):
        blob = " ".join(
            str(x)
            for x in (
                row.job_title,
                row.skills_required,
                row.skills_preferred,
                row.job_description,
                row.responsibilities,
                row.qualifications,
            )
            if pd.notna(x)
        )
        extracted = extract_skills(blob, kp)
        job_skill_lists.append("|".join(extracted))
        job_years.append(parse_job_years(row.experience_required))
    jobs_out = jobs.copy()
    jobs_out["extracted_skills"] = job_skill_lists
    jobs_out["years_required"] = job_years
    jobs_out["n_extracted_skills"] = jobs_out["extracted_skills"].map(
        lambda s: 0 if not s else s.count("|") + 1
    )
    jobs_out.to_parquet(OUT_DIR / "jobs_features.parquet", index=False)

    res_skill_lists = []
    res_years = []
    syn_flags = []
    for row in res.itertuples(index=False):
        blob = " ".join(
            str(x)
            for x in (row.job_titles, row.skills, row.experience, row.projects, row.resume_text)
            if pd.notna(x)
        )
        extracted = extract_skills(blob, kp)
        res_skill_lists.append("|".join(extracted))
        res_years.append(parse_resume_years(row.experience, row.resume_text))
        syn_flags.append(bool(re.search(r"SYNTHETIC", str(row.source or ""), re.I)))
    res_out = res.copy()
    res_out["extracted_skills"] = res_skill_lists
    res_out["years_experience"] = res_years
    res_out["is_synthetic"] = syn_flags
    res_out["n_extracted_skills"] = res_out["extracted_skills"].map(
        lambda s: 0 if not s else s.count("|") + 1
    )
    res_out.to_parquet(OUT_DIR / "resumes_features.parquet", index=False)

    summary = {
        "jobs_rows": int(len(jobs_out)),
        "resumes_rows": int(len(res_out)),
        "resumes_synthetic": int(res_out["is_synthetic"].sum()),
        "resumes_real": int((~res_out["is_synthetic"]).sum()),
        "jobs_with_extracted_skills": int((jobs_out["n_extracted_skills"] > 0).sum()),
        "resumes_with_extracted_skills": int((res_out["n_extracted_skills"] > 0).sum()),
        "job_extracted_skills_median": float(jobs_out["n_extracted_skills"].median()),
        "resume_extracted_skills_median": float(res_out["n_extracted_skills"].median()),
        "jobs_years_nonnull": int(jobs_out["years_required"].notna().sum()),
        "resumes_years_nonnull": int(res_out["years_experience"].notna().sum()),
        "lexicon": lex_stats,
        "paths": {
            "jobs": str(OUT_DIR / "jobs_features.parquet"),
            "resumes": str(OUT_DIR / "resumes_features.parquet"),
        },
    }
    (OUT_DIR / "feature_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (MODELS / "skill_normalization_policy.json").write_text(
        json.dumps(POLICY, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
