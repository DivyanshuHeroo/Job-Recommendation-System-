#!/usr/bin/env python3
"""Phase 2 justified cleaning copies. Originals in data/raw and master CSVs are not modified."""
from __future__ import annotations

import csv
import html as htmlmod
import json
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_JOBS = ROOT / "data" / "processed" / "jobs_master.csv"
SRC_RES = ROOT / "data" / "processed" / "resumes_master.csv"
OUT_DIR = ROOT / "data" / "processed" / "phase2"
LOG_PATH = OUT_DIR / "cleaning_log.csv"
SUMMARY_PATH = OUT_DIR / "cleaning_summary.json"

HTML_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"[ \t]+")
NL_RE = re.compile(r"\n{3,}")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
ERROR_BOILER = "[ERROR] Insufficient extractable content"


def clean_text(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return value
    text = str(value)
    text = htmlmod.unescape(text)
    text = HTML_RE.sub(" ", text)
    text = CTRL_RE.sub(" ", text)
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = WS_RE.sub(" ", text)
    text = NL_RE.sub("\n\n", text)
    return text.strip()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = pd.read_csv(SRC_JOBS, low_memory=False)
    res = pd.read_csv(SRC_RES, low_memory=False)
    log_rows = []
    now = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime(
        "%Y-%m-%d %H:%M %Z"
    )

    n_jobs_in = len(jobs)
    blank_title = jobs.job_title.isna() | (jobs.job_title.fillna("").astype(str).str.strip() == "")
    error_desc = jobs.job_description.fillna("").astype(str).str.contains(ERROR_BOILER, regex=False)
    drop_mask = blank_title | error_desc
    for _, row in jobs.loc[drop_mask].iterrows():
        reasons = []
        if bool(blank_title.loc[row.name]):
            reasons.append("missing_or_blank_job_title")
        if bool(error_desc.loc[row.name]):
            reasons.append("extraction_error_boilerplate_description")
        log_rows.append(
            {
                "table": "jobs",
                "record_id": row["job_id"],
                "action": "remove",
                "reason": ";".join(reasons),
                "fields_modified": "",
            }
        )
    jobs_kept = jobs.loc[~drop_mask].copy()

    text_fields = ["job_title", "company_name", "location", "job_description", "responsibilities", "qualifications"]
    n_html = int(jobs_kept["job_description"].fillna("").astype(str).str.contains(HTML_RE, regex=True).sum())
    n_ws = int(jobs_kept["job_description"].fillna("").astype(str).str.contains(r"[ \t]{3,}|\n{3,}", regex=True).sum())
    n_email = int(jobs_kept["job_description"].fillna("").astype(str).map(lambda x: bool(EMAIL_RE.search(x))).sum())
    for col in text_fields:
        if col in jobs_kept.columns:
            jobs_kept[col] = jobs_kept[col].map(clean_text)
    log_rows.append(
        {
            "table": "jobs",
            "record_id": "(many)",
            "action": "modify",
            "reason": "strip_html;collapse_whitespace;strip_control_chars;redact_email_like_as_[EMAIL]",
            "fields_modified": ",".join(text_fields),
        }
    )

    jobs_out = OUT_DIR / "jobs_master_clean.csv"
    jobs_kept.to_csv(jobs_out, index=False)
    n_jobs_out = len(jobs_kept)

    n_res_in = len(res)
    res_kept = res.copy()
    n_html_r = int(res_kept["resume_text"].fillna("").astype(str).str.contains(HTML_RE, regex=True).sum())
    n_ws_r = int(res_kept["resume_text"].fillna("").astype(str).str.contains(r"[ \t]{3,}|\n{3,}", regex=True).sum())
    res_text_fields = ["education", "degree", "skills", "experience", "projects", "job_titles", "resume_text"]
    for col in res_text_fields:
        if col in res_kept.columns:
            res_kept[col] = res_kept[col].map(clean_text)
    log_rows.append(
        {
            "table": "resumes",
            "record_id": "(many)",
            "action": "modify",
            "reason": "strip_html;collapse_whitespace;strip_control_chars;redact_email_like_as_[EMAIL]",
            "fields_modified": ",".join(res_text_fields),
        }
    )
    res_out = OUT_DIR / "resumes_master_clean.csv"
    res_kept.to_csv(res_out, index=False)

    with LOG_PATH.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["table", "record_id", "action", "reason", "fields_modified"]
        )
        w.writeheader()
        w.writerows(log_rows)

    summary = {
        "generated_at": now,
        "note": "Masters and raw files were not modified. Skills/occupations had no justified row-level cleaning.",
        "jobs": {
            "input_path": str(SRC_JOBS),
            "output_path": str(jobs_out),
            "rows_in": n_jobs_in,
            "rows_out": n_jobs_out,
            "removed": n_jobs_in - n_jobs_out,
            "removed_blank_title": int(blank_title.sum()),
            "removed_extraction_error": int(error_desc.sum()),
            "descriptions_with_html_before": n_html,
            "descriptions_heavy_whitespace_before": n_ws,
            "email_like_redacted": n_email,
            "fields_modified": text_fields,
            "fields_not_invented": [
                "location",
                "country",
                "education_required",
                "salary",
            ],
        },
        "resumes": {
            "input_path": str(SRC_RES),
            "output_path": str(res_out),
            "rows_in": n_res_in,
            "rows_out": len(res_kept),
            "removed": 0,
            "html_before": n_html_r,
            "heavy_whitespace_before": n_ws_r,
            "fields_modified": res_text_fields,
            "real_vs_synthetic_preserved": True,
        },
        "skills": {
            "copy_written": False,
            "reason": "No blank names, no HTML, no source+name duplicates. Similar-but-distinct names were not merged.",
        },
        "occupations": {
            "copy_written": False,
            "reason": "O*NET and ESCO tables are already clean taxonomies; no justified edits.",
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
