#!/usr/bin/env python3
"""Write Phase 2 EDA notebooks (05–08). Does not overwrite 01–03."""
from pathlib import Path
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
FIG = "Path('../reports/phase2_figures')"

BOOT = f"""
from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['figure.figsize'] = (9, 5)
plt.rcParams['axes.grid'] = False
plt.rcParams['figure.facecolor'] = 'white'

HERE = Path.cwd()
ROOT = HERE if (HERE / 'data' / 'processed' / 'jobs_master.csv').exists() else HERE.parent
FIGDIR = ROOT / 'reports' / 'phase2_figures'
FIGDIR.mkdir(parents=True, exist_ok=True)
print('Project root:', ROOT)
"""


def md(s):
    return new_markdown_cell(s)


def code(s):
    return new_code_cell(s.strip("\n") + "\n")


def write(name, cells):
    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
    )
    path = NB / name
    path.write_text(nbf.writes(nb), encoding="utf-8")
    print("wrote", path)


write(
    "05_comprehensive_job_eda.ipynb",
    [
        md(
            """# 05 — Comprehensive job EDA

This notebook is **exploratory data analysis only**. It does not train models, build embeddings, or recommend jobs.

We look at `jobs_master.csv`: 48,000 unique job postings collected in Phase 1. Most of them are English IT jobs from the Djinni research corpus. A smaller set comes from public employer career sites (with location and salary), plus a few other public tables.

**How to read this notebook:** each section first explains the idea in plain language, then runs pandas code and draws a Matplotlib chart.

**Important:** missing values are left as missing. We do not invent location, education, or salary.
"""
        ),
        code(BOOT),
        code(
            """
jobs = pd.read_csv(ROOT / 'data/processed/jobs_master.csv', low_memory=False)
print('Rows, columns:', jobs.shape)
print('Unique job_id:', jobs.job_id.nunique())
print('Duplicate job_id:', int(jobs.job_id.duplicated().sum()))
print('\\nColumn names:')
print(list(jobs.columns))
jobs.head(2)
"""
        ),
        md(
            """## 1. What is in each column?

Think of each row as one job posting. Some columns are always filled (id, description, source). Others are **sparse**: the original dataset simply did not have that information.

| Column | Meaning | Typical coverage |
|---|---|---|
| `job_id` | Internal unique id from Phase 1 | 100% |
| `job_title` | Posted title | almost 100% |
| `company_name` | Employer name | ~99% |
| `job_description` | Full text | 100% |
| `skills_required` | Usually a single Djinni keyword such as `Python` | ~88% |
| `experience_required` | Often `2y` / `3y` / `5y` | ~89% |
| `location`, `country`, `salary`, `employment_type` | Mostly only on the ATS salary dataset | ~7–10% |
| `education_required` | Never present in the sources | 0% |
| `source` / `source_dataset` | Provenance | 100% |
"""
        ),
        md("## 2. Missingness\n\nA high missing rate does **not** always mean a broken file. It often means the source never recorded that field. Inventing Ukraine as the country for Djinni jobs would be dishonest, so those cells stay empty."),
        code(
            """
miss = jobs.isna().mean().mul(100).sort_values(ascending=True)
print(miss.round(2).to_string())
ax = miss.plot(kind='barh', color='#4C78A8')
ax.set_xlabel('% of rows missing')
ax.set_title('Missing values in jobs_master')
plt.tight_layout()
plt.savefig(FIGDIR / '05_jobs_missing.png', dpi=120)
plt.show()
"""
        ),
        md("## 3. Where did the jobs come from?\n\nPhase 1 mixed several public datasets. Djinni dominates because it is the only large full-text IT corpus we could download without Kaggle login."),
        code(
            """
src = jobs.source_dataset.value_counts()
print(src)
ax = src.plot(kind='barh', color='#F58518')
ax.set_xlabel('Number of jobs')
ax.set_title('Jobs by source dataset')
plt.tight_layout()
plt.savefig(FIGDIR / '05_jobs_by_source.png', dpi=120)
plt.show()
"""
        ),
        md(
            """## 4. Titles, companies, and a coarse role grouping

There are tens of thousands of distinct titles (`DevOps Engineer`, `Java Developer`, …). For a chart we apply **keyword rules to the title string only**. This grouping is for EDA. It is not a new stored field and it is not a trained classifier. Titles that do not match a rule are `other / unclassified` — many real roles (recruiter, sales, support, designer) land there on purpose.
"""
        ),
        code(
            """
print('Unique titles:', jobs.job_title.nunique(dropna=True))
print('Unique companies:', jobs.company_name.nunique(dropna=True))
print('\\nMost frequent titles:')
print(jobs.job_title.fillna('(missing)').str.strip().value_counts().head(15))

CATS = [
    ('data scientist', r'data scient'),
    ('data analyst', r'data analys|business intelligence|bi analyst'),
    ('ml / ai / nlp / genai', r'\\bml\\b|machine learning|deep learning|\\bnlp\\b|genai|generative ai|artificial intelligence|ai engineer'),
    ('data engineer', r'data engineer|analytics engineer'),
    ('software / backend', r'backend|back-end|software engineer|software developer|\\.net|java developer|python developer'),
    ('frontend', r'frontend|front-end|react|vue|angular'),
    ('fullstack', r'full.?stack'),
    ('devops / cloud / sre', r'devops|sre|site reliability|cloud engineer|platform engineer|kubernetes'),
    ('mlops', r'mlops|ml ops'),
    ('product / ba / pm', r'product manager|product owner|business analyst|product analyst'),
    ('qa / test', r'\\bqa\\b|quality assurance|test engineer|sdet'),
    ('mobile', r'android|ios |mobile engineer|flutter|react native'),
    ('security', r'security engineer|cybersecurity|appsec'),
    ('research scientist', r'research scientist|research engineer'),
    ('computer vision', r'computer vision|\\bcv engineer'),
]

def categorize(title):
    t = str(title).lower()
    for name, pat in CATS:
        if re.search(pat, t):
            return name
    return 'other / unclassified'

jobs['eda_title_category'] = jobs.job_title.map(categorize)
cat = jobs.eda_title_category.value_counts()
print('\\nEDA title groups (not a stored field):')
print(cat)
ax = cat.plot(kind='barh', color='#54A24B')
ax.set_xlabel('Jobs')
ax.set_title('Coarse title groups (keyword rules, EDA only)')
plt.tight_layout()
plt.savefig(FIGDIR / '05_jobs_title_groups.png', dpi=120)
plt.show()
"""
        ),
        md("## 5. Country, employment type, and experience\n\nCountry is filled mainly for the ATS salary scrape (US-heavy). Djinni has no location column. Experience on Djinni is a small set of year buckets (`1y` … `5y`, `no_exp`)."),
        code(
            """
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
jobs.country.fillna('(missing)').value_counts().head(12).plot(kind='barh', ax=axes[0], color='#E45756')
axes[0].set_title('Country (missing = Djinni and others)')
jobs.experience_required.fillna('(missing)').value_counts().head(12).plot(kind='barh', ax=axes[1], color='#72B7B2')
axes[1].set_title('Experience required as stored')
plt.tight_layout()
plt.savefig(FIGDIR / '05_jobs_country_experience.png', dpi=120)
plt.show()
print('Employment type (top):')
print(jobs.employment_type.fillna('(missing)').value_counts().head(12))
print('\\nNote: some priyaagarwal rows put industry labels (Engineering, Consulting) in employment_type. That is a source mapping issue, not new data.')
"""
        ),
        md("## 6. Description length\n\nLength in characters is a simple quality check. Very short text is hard to match on. Very long text is usually a full careers-page dump. Phase 1 already dropped descriptions shorter than 80 characters."),
        code(
            """
jobs['desc_len'] = jobs.job_description.fillna('').astype(str).str.len()
print(jobs.desc_len.describe().round(1))
print('Under 100 chars:', int((jobs.desc_len < 100).sum()))
print('Over 10,000 chars:', int((jobs.desc_len > 10000).sum()))
ax = jobs.desc_len.clip(upper=8000).plot(kind='hist', bins=40, color='#4C78A8', edgecolor='white')
ax.set_xlabel('Description length (chars, clipped at 8,000)')
ax.set_title('Job description length')
plt.tight_layout()
plt.savefig(FIGDIR / '05_jobs_desc_length.png', dpi=120)
plt.show()
"""
        ),
        md("## 7. Text quality flags\n\nWe count HTML tags, long runs of spaces, control characters, and URL-like strings. Counts only — we do not print emails or phone numbers."),
        code(
            """
s = jobs.job_description.fillna('').astype(str)
flags = pd.Series({
    'HTML tags': int(s.str.contains(r'<[^>]+>', regex=True).sum()),
    'Heavy whitespace': int(s.str.contains(r'[ \\t]{3,}|\\n{3,}', regex=True).sum()),
    'Control chars': int(s.map(lambda x: bool(re.search(r'[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f]', x))).sum()),
    'Replacement char U+FFFD': int(s.str.contains('\\ufffd').sum()),
    'Contains URL': int(s.str.contains(r'https?://|www\\.', regex=True).sum()),
    'Email-like (count only)': int(s.str.contains(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}', regex=True).sum()),
})
print(flags)
ax = flags.plot(kind='barh', color='#B279A2')
ax.set_xlabel('Job descriptions')
ax.set_title('Text quality flags (counts, no PII printed)')
plt.tight_layout()
plt.savefig(FIGDIR / '05_jobs_text_flags.png', dpi=120)
plt.show()
print('\\nAnonymized short prefix of one HTML-ish description (public job text, emails stripped):')
hit = s[s.str.contains(r'<[^>]+>', regex=True)]
if len(hit):
    sample = re.sub(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}', '[EMAIL]', hit.iloc[0])
    sample = re.sub(r'\\s+', ' ', sample).strip()[:120]
    print(sample + '...')
"""
        ),
        md("## 8. Duplicates\n\nPhase 1 already dropped exact title+company+description hashes. What remains are **same title at the same company with different full text** (for example two openings, or a rewrite). We log them; we do not silently drop them."),
        code(
            """
key = jobs.assign(
    t=jobs.job_title.fillna('').str.strip().str.casefold(),
    c=jobs.company_name.fillna('').str.strip().str.casefold(),
)
print('Rows sharing title+company with another row:', int(key.duplicated(['t','c']).sum()))
print('Blank titles:', int((jobs.job_title.fillna('').str.strip()=='').sum() + jobs.job_title.isna().sum()))
print('Structured skills_required filled:', int(jobs.skills_required.notna().sum()))
print('skills_preferred filled (synthetic jobs only):', int(jobs.skills_preferred.notna().sum()))
"""
        ),
        md(
            """## 9. What this means

- The master is large enough for NLP on **job description + title**.
- Structured filters (country, salary, education) will only work on a small slice.
- `skills_required` is usually one keyword, not a skill list — later skill extraction must come from the description.
- Phase 2 writes a cleaned copy under `data/processed/phase2/` (HTML/whitespace). The file you loaded here is the untouched master.
"""
        ),
    ],
)

write(
    "06_comprehensive_resume_eda.ipynb",
    [
        md(
            """# 06 — Comprehensive resume EDA

Exploratory analysis only. **No model training.**

The resume master mixes two kinds of rows. Keep them distinct:

1. **Anonymized real** Djinni candidate profiles (3,000). These are real people whose public research corpus was already anonymized. Residual names can still appear. We **never print resume body text** in this notebook.
2. **Synthetic** LLM-generated resumes (2,000). Labeled `SYNTHETIC` in `source`. Not real people.

PII policy: report **counts** of email-like or phone-like strings only. Do not print the matching text.
"""
        ),
        code(BOOT),
        code(
            """
res = pd.read_csv(ROOT / 'data/processed/resumes_master.csv', low_memory=False)
res['is_synthetic'] = res.source.str.contains('SYNTHETIC', na=False)
print('Rows:', len(res))
print('Unique resume_id:', res.resume_id.nunique())
print(res.is_synthetic.map({True: 'synthetic', False: 'anonymized_real'}).value_counts())
print('\\nColumns:', list(res.columns))
# Show only non-text columns so we never dump CV bodies
res.drop(columns=['resume_text']).head(3)
"""
        ),
        md("## 1. Missing fields\n\n`institution` and `certifications` are empty for **every** row — the sources did not provide them. Education and degree are filled only on synthetic rows. We do not invent schools or certificates."),
        code(
            """
miss = res.isna().mean().mul(100).sort_values()
print(miss.round(2).to_string())
ax = miss.plot(kind='barh', color='#4C78A8')
ax.set_xlabel('% missing')
ax.set_title('Missing values in resumes_master')
plt.tight_layout()
plt.savefig(FIGDIR / '06_resumes_missing.png', dpi=120)
plt.show()
"""
        ),
        md("## 2. Real vs synthetic\n\nSynthetic rows are shorter and more uniform because they were generated from a template (summary + three bullets + a skill list). Real Djinni CVs vary much more in length."),
        code(
            """
res['text_len'] = res.resume_text.fillna('').astype(str).str.len()
print(res.groupby(res.is_synthetic)['text_len'].describe().round(1))
fig, ax = plt.subplots()
res.loc[~res.is_synthetic, 'text_len'].clip(upper=3000).plot(kind='hist', bins=30, alpha=0.6, ax=ax, label='anonymized real', color='#4C78A8')
res.loc[res.is_synthetic, 'text_len'].clip(upper=3000).plot(kind='hist', bins=20, alpha=0.6, ax=ax, label='synthetic', color='#F58518')
ax.set_xlabel('resume_text length (chars, clipped at 3,000)')
ax.set_title('Resume length: real vs synthetic')
ax.legend()
plt.tight_layout()
plt.savefig(FIGDIR / '06_resumes_length_by_type.png', dpi=120)
plt.show()
"""
        ),
        md("## 3. Stated job titles\n\nThese are role labels (`Software Engineer`, `QA Engineer`), not personal names. They are safe to count."),
        code(
            """
print(res.job_titles.fillna('(missing)').value_counts().head(15))
ax = res.job_titles.fillna('(missing)').value_counts().head(15).plot(kind='barh', color='#54A24B')
ax.set_xlabel('Resumes')
ax.set_title('Most common job_titles in the resume master')
plt.tight_layout()
plt.savefig(FIGDIR / '06_resumes_titles.png', dpi=120)
plt.show()
print('\\nFilled structured fields:')
for c in ['education','degree','institution','skills','experience','projects','certifications']:
    print(f'  {c:16} {int(res[c].notna().sum()):5} / {len(res)}')
"""
        ),
        md("## 4. Text quality and PII signals (counts only)\n\nWe scan for HTML, odd whitespace, and email/phone-shaped strings. Matches are **not printed**."),
        code(
            """
def flag_counts(series):
    s = series.fillna('').astype(str)
    email = s.str.contains(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}', regex=True)
    phone = s.map(lambda t: any(len(re.sub(r'\\D','', p)) >= 10 for p in re.findall(r'(?:(?:\\+|00)\\d{1,3}[\\s.-]?)?(?:\\(?\\d{2,4}\\)?[\\s.-]?)?\\d{3,4}[\\s.-]?\\d{3,4}', t)))
    return pd.Series({
        'HTML': int(s.str.contains(r'<[^>]+>', regex=True).sum()),
        'Heavy whitespace': int(s.str.contains(r'[ \\t]{3,}|\\n{3,}', regex=True).sum()),
        'URL-like': int(s.str.contains(r'https?://|www\\.', regex=True).sum()),
        'Email-like': int(email.sum()),
        'Phone-like': int(phone.sum()),
    })

real_flags = flag_counts(res.loc[~res.is_synthetic, 'resume_text'])
syn_flags = flag_counts(res.loc[res.is_synthetic, 'resume_text'])
flags = pd.DataFrame({'anonymized_real': real_flags, 'synthetic': syn_flags})
print(flags)
ax = flags.plot(kind='barh')
ax.set_xlabel('Resumes')
ax.set_title('Text / PII-shaped flags (counts only, no strings printed)')
plt.tight_layout()
plt.savefig(FIGDIR / '06_resumes_text_flags.png', dpi=120)
plt.show()
print('Duplicate resume_text rows:', int(res.resume_text.fillna('').duplicated().sum()))
print('\\nPrivacy reminder: Djinni CVs were regex-filtered in Phase 1. Residual names can still exist. Review before any public demo.')
"""
        ),
        md(
            """## 5. Quality takeaway

- All 5,000 rows have usable `resume_text` (shortest 123 characters).
- Synthetic CVs are consistent but shallow; they should never be presented as real candidates.
- Structured education exists only for synthetic rows. Real CVs need later NLP to parse education from `resume_text`.
- Do not use this table for identity, contact, or demographic inference.
"""
        ),
    ],
)

write(
    "07_skills_and_occupation_eda.ipynb",
    [
        md(
            """# 07 — Skills and occupations EDA

Exploratory analysis of the **taxonomies**, not of extracted skills from job text.

Phase 1 rule still holds: **do not merge similar-but-distinct skill names**. `Python` and `Python (programming)` would stay two rows if both existed. A lowercase copy (`normalized_skill_name`) is only for counting collisions.
"""
        ),
        code(BOOT),
        code(
            """
sk = pd.read_csv(ROOT / 'data/processed/skills_master.csv', low_memory=False)
onet = pd.read_csv(ROOT / 'data/raw/occupations/onet_occupation_data.csv', dtype=str)
esco = pd.read_csv(ROOT / 'data/raw/occupations/esco_maudgrol_occupations_en.csv', dtype=str)
print('skills_master', sk.shape)
print('O*NET occupations', onet.shape)
print('ESCO occupations', esco.shape)
print('\\nSkill columns:', list(sk.columns))
sk.head(3)
"""
        ),
        md("## 1. Skills by source\n\nESCO is the large European skills list. O*NET software names are workplace examples of tools (Excel, Jira, …). A tiny synthetic list (73 names) is labeled as **not** an official taxonomy."),
        code(
            """
src = sk.source.value_counts()
print(src)
ax = src.plot(kind='barh', color='#F58518')
ax.set_xlabel('Skill rows')
ax.set_title('skills_master by source')
plt.tight_layout()
plt.savefig(FIGDIR / '07_skills_by_source.png', dpi=120)
plt.show()
"""
        ),
        md("## 2. Unique names vs normalized names\n\n`skill_id` is unique. The same original name can appear twice if two sources listed it (for example ESCO and O*NET both have `JavaScript`). That is intentional. We do not collapse them."),
        code(
            """
print('Rows:', len(sk))
print('Unique skill_id:', sk.skill_id.nunique())
print('Unique skill_name:', sk.skill_name.nunique(dropna=True))
print('Unique normalized_skill_name:', sk.normalized_skill_name.nunique(dropna=True))
print('Duplicate original names (across sources):', int(sk.duplicated(['skill_name']).sum()))
print('Duplicate source+name (should be 0):', int(sk.duplicated(['source','skill_name']).sum()))
print('\\nNames that appear more than once:')
print(sk.skill_name.value_counts()[sk.skill_name.value_counts() > 1].head(15))
"""
        ),
        md("## 3. Categories\n\nESCO uses `skill/competence` vs `knowledge`. O*NET software rows use the O*NET element name (for example `Analytical or scientific software`)."),
        code(
            """
cat = sk.skill_category.fillna('(missing)').value_counts().head(15)
print(cat)
ax = cat.plot(kind='barh', color='#54A24B')
ax.set_xlabel('Rows')
ax.set_title('Top skill_category values')
plt.tight_layout()
plt.savefig(FIGDIR / '07_skills_categories.png', dpi=120)
plt.show()
print('\\nMissing source_definition:', int(sk.source_definition.isna().sum()))
print('Missing alternative_names:', int(sk.alternative_names.isna().sum()))
print('Occupation filled:', int(sk.occupation.notna().sum()), '/', len(sk))
print('Skill names with more than one occupation value:',
      int((sk.dropna(subset=['skill_name','occupation']).groupby('skill_name')['occupation'].nunique() > 1).sum()))
"""
        ),
        md("## 4. Occupations\n\nTwo official taxonomies, **not merged**: US O*NET (1,016 detailed occupations) and EU ESCO (2,942 occupations with ISCO groups). Occupation–skill links in `skills_master` are sparse: occupation is filled only when an O*NET software example mapped to a single occupation."),
        code(
            """
print('O*NET columns', list(onet.columns))
print('O*NET unique codes', onet['O*NET-SOC Code'].nunique())
print(onet.head(2))
print('\\nESCO columns', list(esco.columns))
print('ESCO unique URI', esco.conceptUri.nunique())
print(esco[['preferredLabel','iscoGroup']].head(2))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(['O*NET occupations', 'ESCO occupations'], [len(onet), len(esco)], color=['#4C78A8','#F58518'])
axes[0].set_title('Occupation table sizes')
axes[0].set_ylabel('Rows')
filled = pd.Series({
    'occupation filled': int(sk.occupation.notna().sum()),
    'occupation empty': int(sk.occupation.isna().sum()),
})
filled.plot(kind='bar', ax=axes[1], color=['#54A24B','#E45756'])
axes[1].set_title('skills_master occupation field')
axes[1].tick_params(axis='x', rotation=20)
plt.tight_layout()
plt.savefig(FIGDIR / '07_occupations_overview.png', dpi=120)
plt.show()
"""
        ),
        md(
            """## 5. Takeaway for later skill extraction

- Use ESCO + O*NET as **lookup dictionaries**, not as the skills mentioned in a given job.
- Do not auto-merge `JS` with `JavaScript` in this table. That is a later normalization choice with its own log.
- Official ESCO occupation–skill relations still live in the large JSON under `data/raw/occupations/` and were not exploded into the master (to avoid silently merging context).
"""
        ),
    ],
)

write(
    "08_job_resume_data_compatibility.ipynb",
    [
        md(
            """# 08 — Job–resume field compatibility

Before anyone builds a matcher, we ask a boring but important question: **which columns can actually be compared?**

We do **not** invent missing fields. If jobs have no `education_required`, we cannot score education from a structured column. We might later parse education from text — that is a new extraction step, not a hidden field.
"""
        ),
        code(BOOT),
        code(
            """
jobs = pd.read_csv(ROOT / 'data/processed/jobs_master.csv', low_memory=False)
res = pd.read_csv(ROOT / 'data/processed/resumes_master.csv', low_memory=False)
sk = pd.read_csv(ROOT / 'data/processed/skills_master.csv', low_memory=False)
print(len(jobs), 'jobs,', len(res), 'resumes,', len(sk), 'skill rows')
"""
        ),
        md("## 1. Coverage matrix\n\nGreen-ish bars mean the field is usually present. Compare left (jobs) with right (resumes)."),
        code(
            """
job_cov = (jobs.notna().mean() * 100).sort_values()
res_cov = (res.notna().mean() * 100).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
job_cov.plot(kind='barh', ax=axes[0], color='#4C78A8')
axes[0].set_title('% jobs with a non-null value')
axes[0].set_xlim(0, 100)
res_cov.plot(kind='barh', ax=axes[1], color='#F58518')
axes[1].set_title('% resumes with a non-null value')
axes[1].set_xlim(0, 100)
plt.tight_layout()
plt.savefig(FIGDIR / '08_field_coverage.png', dpi=120)
plt.show()
"""
        ),
        md(
            """## 2. Pairwise compatibility (no invented fields)

| Resume field | Job field | Usable now? | Why |
|---|---|---|---|
| `resume_text` | `job_description` | **Yes — primary** | Both are free text on every row |
| `job_titles` | `job_title` | **Yes** | Both populated |
| `skills` | `skills_required` | **Partial** | Jobs: usually one Djinni keyword. Real resumes: one keyword. Synthetic resumes: a list of 5–8 tools |
| `experience` | `experience_required` | **Weak** | Jobs use `2y`/`3y`. Resumes mix years, seniority words, and bullets |
| `education` / `degree` | `education_required` | **No** | Job education is 100% missing |
| `institution` | — | **No** | 100% missing on resumes |
| `certifications` | — | **No** | 100% missing on resumes |
| `projects` | — | **Weak** | Only some Djinni CVs; jobs have no projects column |
| (none) | `location` / `country` / `salary` | **Job-only** | Resumes have no geography or pay |
"""
        ),
        md("## 3. Skill-token overlap\n\nA naive split on commas and pipes — **not** embeddings. This only shows whether the *structured* skill strings already share vocabulary."),
        code(
            """
def tokens(text):
    if pd.isna(text):
        return set()
    parts = re.split(r'[|,;/]|\\n', str(text).lower())
    out = set()
    for p in parts:
        p = re.sub(r'[^a-z0-9+#.\\- ]', '', p).strip()
        if 1 < len(p) < 40:
            out.add(p)
    return out

job_tok = set().union(*jobs.skills_required.map(tokens))
res_tok = set().union(*res.skills.map(tokens))
tax = set(sk.normalized_skill_name.dropna().astype(str).str.strip().str.casefold())
overlap = job_tok & res_tok
print('Unique structured job skill tokens:', len(job_tok))
print('Unique structured resume skill tokens:', len(res_tok))
print('Overlap job ∩ resume:', len(overlap))
print('Job tokens found in ESCO/O*NET taxonomy:', len(job_tok & tax))
print('Resume tokens found in taxonomy:', len(res_tok & tax))
print('Taxonomy size:', len(tax))

counts = pd.Series({
    'job structured tokens': len(job_tok),
    'resume structured tokens': len(res_tok),
    'job ∩ resume': len(overlap),
    'job ∩ taxonomy': len(job_tok & tax),
    'resume ∩ taxonomy': len(res_tok & tax),
})
ax = counts.plot(kind='barh', color='#72B7B2')
ax.set_title('Structured skill-token overlap (no embeddings)')
plt.tight_layout()
plt.savefig(FIGDIR / '08_skill_token_overlap.png', dpi=120)
plt.show()
print('\\nThis overlap is small because Djinni skills_required is usually one keyword (Python, Java),')
print('while the taxonomy has 22k official names. Later phases must extract skills from job_description.')
"""
        ),
        md("## 4. Role coverage vs resume titles\n\nUsing the same keyword groups as notebook 05. Many jobs sit in `other / unclassified` (recruiting, sales, design, support). Resumes in this sample are more concentrated on generic tech/business titles."),
        code(
            """
CATS = [
    ('data scientist', r'data scient'),
    ('data analyst', r'data analys|bi analyst'),
    ('ml / ai', r'machine learning|\\bml\\b|\\bnlp\\b|genai|artificial intelligence'),
    ('data engineer', r'data engineer'),
    ('software / backend', r'backend|software engineer|java developer|python developer'),
    ('frontend', r'frontend|front-end|react|angular'),
    ('fullstack', r'full.?stack'),
    ('devops / cloud', r'devops|sre|cloud engineer'),
    ('product / ba / pm', r'product manager|business analyst|product analyst'),
    ('qa / test', r'\\bqa\\b|test engineer'),
    ('mobile', r'android|ios |mobile'),
]

def categorize(title):
    t = str(title).lower()
    for name, pat in CATS:
        if re.search(pat, t):
            return name
    return 'other / unclassified'

jc = jobs.job_title.map(categorize).value_counts()
rc = res.job_titles.map(categorize).value_counts()
cmp = pd.DataFrame({'jobs': jc, 'resumes': rc}).fillna(0).astype(int)
print(cmp.sort_values('jobs', ascending=False))
ax = cmp.sort_values('jobs').plot(kind='barh')
ax.set_title('Title groups: jobs vs resumes (keyword rules)')
plt.tight_layout()
plt.savefig(FIGDIR / '08_title_group_jobs_vs_resumes.png', dpi=120)
plt.show()
"""
        ),
        md(
            """## 5. NLP readiness (honest)

**Ready without new fields**
- Text-to-text matching: `resume_text` vs `job_description`
- Title similarity: `job_titles` vs `job_title`
- Source-aware evaluation (keep synthetic rows in a separate bucket)

**Not ready as structured features**
- Education match (job side empty)
- Location / salary match (resume side empty; job side sparse)
- Fine-grained skill match from columns alone (job `skills_required` is too coarse)

**Next phase should**
1. Extract skills from job descriptions against ESCO/O*NET **without merging names until a logged decision**.
2. Parse years of experience from both texts into a comparable number.
3. Keep real vs synthetic resumes split in every metric.
4. Not build a recommender until those extractors exist.
"""
        ),
    ],
)

print("all notebooks written")
