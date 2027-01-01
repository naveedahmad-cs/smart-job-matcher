# Smart Job Matcher

Smart Job Matcher is a job-matching project I am building during a 6-week
Applied AI & Machine Learning virtual internship. The idea is simple: a
fresh graduate enters their skills, and the system compares them with job
postings, shows the closest matches, and points out which skills are
missing.

Week 1 is the foundation: a clean repository, a reproducible synthetic
dataset, and tests that prove the data generation is deterministic.
Week 2 adds the skill normaliser and a frozen evaluation-set design.
Week 3 adds the hybrid keyword and TF-IDF ranker in
`src/matching/hybrid_ranker.py`, with an offline comparison against
keyword-only matching in `reports/hybrid_vs_keyword.md`.

## Setup

You need Python 3.12 or 3.13. Three steps:

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install the pinned dependencies and the project package
pip install -r requirements.txt -c constraints.txt
pip install -e .

# 3. Generate the dataset and run the tests
python -m matcher.data_gen
python -m pytest
```

No API keys are needed. `.env.example` only shows placeholder config names;
never commit a real `.env` file.

## Sample output

Running the generator prints:

```text
candidates: 300
jobs: 60
outcomes: 1200
Written to data/synthetic
```

It writes three JSONL files into `data/synthetic/`:

| File | Records | Fields |
| --- | ---: | --- |
| `candidates.jsonl` | 300 | candidate_id, city, years_exp, raw_skills, resume_text |
| `jobs.jsonl` | 60 | job_id, title, required_skills, preferred_skills, created_at |
| `outcomes.jsonl` | 1,200 | candidate_id, job_id, applied_at, shortlisted |

## Reproducibility

The generator uses a fixed seed (`random.Random(42)`), so repeated runs
on the same Python version produce byte-identical files. `tests/test_data_gen.py` proves this by calling
`generate_dataset(seed=42)` twice and asserting the results are equal, and
by comparing the written files byte for byte.

The data is synthetic and deliberately a little messy: mixed casing such
as "Python" and "python ", aliases such as "Node.js" and "NodeJS", and
sparse fresh-graduate profiles. Cleaning that up is the Week 2 task. No
real candidates, companies, or resumes are used anywhere in this project.

## Repository layout

```text
smart-job-matcher/
|-- data/synthetic/          generated JSONL dataset
|-- data/evaluation/         frozen golden evaluation pairs
|-- reports/                 offline evaluation reports
|-- src/matching/            Week 3 hybrid ranker and evaluation
|-- src/matcher/
|   |-- data_gen.py          seeded synthetic data generator
|   |-- taxonomy/            Week 2: skill normaliser
|   |-- ranking/             reserved for later ranking work
|   |-- safety/              Week 4: fairness and prompt guardrails
|   `-- api/                 Week 3: FastAPI routes
|-- tests/                   reproducibility, parser and ranker tests
|-- .env.example             placeholder config only
|-- .gitignore
|-- LICENSE
|-- pyproject.toml           packaging metadata
|-- requirements.txt         pinned dependencies
|-- constraints.txt          pinned transitive dependencies
`-- README.md
```

## Hybrid ranker

```python
from matching.hybrid_ranker import HybridRanker, rank_jobs

ranked = rank_jobs(
    {"skills": ["Python", "SQL"], "resume_text": "Built payment APIs"},
    [{
        "job_id": "JOB-1",
        "title": "Python API Developer",
        "required_skills": ["Python", "FastAPI", "SQL"],
        "preferred_skills": ["Docker"],
        "description": "Build payment APIs and billing workflows",
    }],
    top_k=10,
)
print(ranked[0]["final_score"], ranked[0]["match_reasons"])

# For many candidates against the same jobs, fit TF-IDF once and reuse:
# ranker = HybridRanker(jobs)
# ranked = ranker.rank(candidate, top_k=10)
```

Reproduce the keyword-only versus hybrid evaluation with
`PYTHONPATH=src python -m matching.evaluation`. The frozen golden
set is `data/evaluation/golden_v1.jsonl`, SHA-256
`e699d79a2e817fadea693a75d7322286dbd5c7c0cbf01748252d244366f5bb07`.

## Plan

- Week 1: repository setup, reproducible synthetic dataset, tests
- Week 2: skill taxonomy and normaliser, SQL/PostgreSQL
- Week 3: hybrid ranking model and FastAPI routes
- Week 4: fairness checks and prompt guardrails
- Week 5: real-time matching API
- Week 6: deployment and capstone write-up

## Author

Naveed Ahmad — BS Computer Science student at Government College University
Faisalabad, focused on data engineering and applied machine learning.
