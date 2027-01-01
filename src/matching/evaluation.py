"""Offline evaluation for keyword-only versus hybrid ranking.

The Week 2 specification designed a frozen 120-pair golden set. This
module instantiates that design in the direction ``rank_jobs`` works:
6 candidates ranked against the same 20 jobs, five jobs in each
role family. Keeping 20 jobs per candidate makes Recall@10
meaningful; with only 10 jobs it would always be 100 percent.

Labels are assigned before either ranker is run, using the Week 2
rules: required-skill coverage first, a seniority gap of two bands
or more forcing label 0, and applied evidence separating label 3
from label 2. The keyword baseline uses the same normalised skill
overlap as the hybrid ranker but no text similarity, so the only
difference being measured is the semantic TF-IDF signal.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from matching.hybrid_ranker import HybridRanker, score_breakdown
from matcher.taxonomy.resume_parser import normalize_skill

# Adjacent substitutes from the Week 2 labelling rules. They affect
# the human label, not the ranker score: Flask experience makes a
# candidate a strong FastAPI match even though FastAPI itself is
# missing from the skill list.
ADJACENT: dict[str, set[str]] = {
    "FastAPI": {"Flask", "Django"},
    "React": {"Vue.js", "Angular"},
    "Vue.js": {"React", "Angular"},
    "Angular": {"React", "Vue.js"},
    "PostgreSQL": {"MySQL", "SQLite"},
    "MySQL": {"PostgreSQL", "SQLite"},
}

JOBS: list[dict[str, Any]] = [
    {"job_id":"JOB-B1","title":"Junior Python API Developer","family":"Backend","seniority":"junior","required_skills":["Python","FastAPI","SQL","Pytest"],"preferred_skills":["Docker","PostgreSQL"],"description":"Build payment APIs with authentication, billing workflows and REST endpoints."},
    {"job_id":"JOB-B2","title":"Node Backend Developer","family":"Backend","seniority":"junior","required_skills":["JavaScript","Node.js","Express","MongoDB"],"preferred_skills":["TypeScript","Docker"],"description":"Build realtime chat APIs and websocket services."},
    {"job_id":"JOB-B3","title":"Senior Java Backend Engineer","family":"Backend","seniority":"senior","required_skills":["Java","Spring","SQL","Kubernetes"],"preferred_skills":["AWS","Kafka"],"description":"Lead enterprise microservices, distributed systems and platform reliability."},
    {"job_id":"JOB-B4","title":"Django Backend Developer","family":"Backend","seniority":"junior","required_skills":["Python","Django","PostgreSQL","Redis"],"preferred_skills":["Docker","Pytest"],"description":"Build subscription billing, account authentication and REST services."},
    {"job_id":"JOB-B5","title":"Go Platform Engineer","family":"Backend","seniority":"mid","required_skills":["Go","Kubernetes","SQL","Docker"],"preferred_skills":["AWS","Kafka"],"description":"Build high-throughput platform services and distributed infrastructure."},
    {"job_id":"JOB-F1","title":"React Frontend Developer","family":"Frontend","seniority":"junior","required_skills":["JavaScript","React","CSS","HTML"],"preferred_skills":["TypeScript","Jest"],"description":"Build responsive customer interfaces and reusable components."},
    {"job_id":"JOB-F2","title":"Vue Frontend Developer","family":"Frontend","seniority":"junior","required_skills":["JavaScript","Vue.js","CSS","HTML"],"preferred_skills":["TypeScript","Jest"],"description":"Build responsive dashboards and reusable interface components."},
    {"job_id":"JOB-F3","title":"Senior Angular Developer","family":"Frontend","seniority":"senior","required_skills":["TypeScript","Angular","CSS","HTML"],"preferred_skills":["Jest","Docker"],"description":"Lead enterprise dashboard architecture and frontend platform work."},
    {"job_id":"JOB-F4","title":"React Native Developer","family":"Frontend","seniority":"junior","required_skills":["JavaScript","React","TypeScript","CSS"],"preferred_skills":["Jest","Git"],"description":"Build mobile customer screens, navigation and reusable components."},
    {"job_id":"JOB-F5","title":"UI Engineer","family":"Frontend","seniority":"junior","required_skills":["HTML","CSS","JavaScript","Git"],"preferred_skills":["React","Jest"],"description":"Build accessible responsive pages, design systems and interface polish."},
    {"job_id":"JOB-D1","title":"Data Analyst","family":"Data","seniority":"junior","required_skills":["SQL","Excel","Python","Pandas"],"preferred_skills":["Power BI","Statistics"],"description":"Analyse business data, build reporting dashboards and explain trends."},
    {"job_id":"JOB-D2","title":"Data Engineer","family":"Data","seniority":"mid","required_skills":["Python","SQL","ETL","Airflow"],"preferred_skills":["Apache Spark","Databricks"],"description":"Build warehouse pipelines, scheduled ingestion and data quality checks."},
    {"job_id":"JOB-D3","title":"Business Intelligence Analyst","family":"Data","seniority":"junior","required_skills":["SQL","Excel","Power BI","Tableau"],"preferred_skills":["Python","Statistics"],"description":"Create executive dashboards, KPI reporting and business insights."},
    {"job_id":"JOB-D4","title":"Analytics Engineer","family":"Data","seniority":"mid","required_skills":["SQL","Python","Airflow","Snowflake"],"preferred_skills":["ETL","Git"],"description":"Model warehouse tables, schedule transformations and test data quality."},
    {"job_id":"JOB-D5","title":"Statistician","family":"Data","seniority":"junior","required_skills":["Statistics","Python","SQL","Excel"],"preferred_skills":["Pandas","Tableau"],"description":"Design experiments, analyse survey data and explain statistical uncertainty."},
    {"job_id":"JOB-A1","title":"Machine Learning Engineer","family":"AI/ML","seniority":"junior","required_skills":["Python","scikit-learn","Pandas","NumPy"],"preferred_skills":["FastAPI","Docker"],"description":"Train predictive models, evaluate experiments and serve predictions."},
    {"job_id":"JOB-A2","title":"NLP Engineer","family":"AI/ML","seniority":"mid","required_skills":["Python","NLP","PyTorch","SQL"],"preferred_skills":["FastAPI","Docker"],"description":"Build text classification and language model services."},
    {"job_id":"JOB-A3","title":"Computer Vision Engineer","family":"AI/ML","seniority":"mid","required_skills":["Python","PyTorch","OpenCV","NumPy"],"preferred_skills":["Docker","AWS"],"description":"Build image recognition models and visual inspection systems."},
    {"job_id":"JOB-A4","title":"MLOps Engineer","family":"AI/ML","seniority":"mid","required_skills":["Python","Docker","Kubernetes","Machine Learning"],"preferred_skills":["AWS","Airflow"],"description":"Deploy model services, monitor drift and automate retraining pipelines."},
    {"job_id":"JOB-A5","title":"Generative AI Developer","family":"AI/ML","seniority":"junior","required_skills":["Python","NLP","FastAPI","SQL"],"preferred_skills":["Docker","Machine Learning"],"description":"Build language model assistants, retrieval workflows and API services."},
]

CANDIDATES: list[dict[str, Any]] = [
    {"candidate_id":"CAND-01","seniority":"junior","evidence":True,"skills":["Python","Flask","SQL","PostgreSQL","Docker"],"resume_text":"Built Flask REST microservices for payments, authentication, subscription billing and account workflows."},
    {"candidate_id":"CAND-02","seniority":"junior","evidence":True,"skills":["JavaScript","React","CSS","HTML","TypeScript","Jest"],"resume_text":"Built responsive customer interfaces, reusable components and accessible mobile screens."},
    {"candidate_id":"CAND-03","seniority":"junior","evidence":True,"skills":["SQL","Excel","Python","Pandas","Power BI","Statistics"],"resume_text":"Analysed business data, built reporting dashboards and explained KPI trends to managers."},
    {"candidate_id":"CAND-04","seniority":"junior","evidence":True,"skills":["Python","scikit-learn","Pandas","NumPy","FastAPI","Docker"],"resume_text":"Trained predictive models, evaluated experiments and served predictions through an API."},
    {"candidate_id":"CAND-05","seniority":"junior","evidence":True,"skills":["JavaScript","Node.js","Express","MongoDB","TypeScript"],"resume_text":"Built realtime chat APIs, websocket services and messaging workflows."},
    {"candidate_id":"CAND-06","seniority":"fresh","evidence":False,"skills":["Python","SQL","Excel"],"resume_text":"Recent graduate seeking an entry level software or data role."},
]

SENIORITY_ORDER = {"fresh": 0, "junior": 1, "mid": 2, "senior": 3}


def label_pair(candidate: dict[str, Any], job: dict[str, Any]) -> int:
    """Assign the Week 2 graded relevance label to one pair."""

    candidate_skills = {
        normalize_skill(skill) for skill in candidate["skills"]
    }
    required = [normalize_skill(skill) for skill in job["required_skills"]]

    exact = sum(skill in candidate_skills for skill in required)
    covered = 0
    for skill in required:
        substitutes = ADJACENT.get(skill, set())
        if skill in candidate_skills or candidate_skills & substitutes:
            covered += 1
    exact_coverage = exact / len(required) if required else 0.0
    coverage = covered / len(required) if required else 0.0

    seniority_gap = SENIORITY_ORDER[job["seniority"]] - SENIORITY_ORDER[
        candidate["seniority"]
    ]
    if seniority_gap >= 2 or coverage < 0.25:
        return 0
    # Adjacent experience can make a candidate strong, but only exact
    # required-skill coverage plus evidence earns the ideal label.
    if exact_coverage >= 0.80 and candidate["evidence"]:
        return 3
    # Strong also needs a family-defining core skill (one of the
    # first two required skills, exact or adjacent). Generic overlap
    # such as Python/SQL alone is adjacent, not strong, otherwise
    # half the catalogue becomes relevant to every Python candidate.
    core_covered = any(
        skill in candidate_skills or candidate_skills & ADJACENT.get(skill, set())
        for skill in required[:2]
    )
    if (coverage >= 0.50 and core_covered) or exact_coverage >= 0.80:
        return 2
    return 1


def hard_negative_type(candidate: dict[str, Any], job: dict[str, Any]) -> str | None:
    """Classify deliberately difficult pairs from the Week 2 design."""

    label = label_pair(candidate, job)
    seniority_gap = SENIORITY_ORDER[job["seniority"]] - SENIORITY_ORDER[
        candidate["seniority"]
    ]
    if seniority_gap >= 2:
        return "seniority-gap"
    if label == 0 and candidate["evidence"]:
        # Experienced profile, wrong stack: text/title similarity can
        # mislead a ranker even though required coverage is poor.
        return "wrong-stack"
    if label == 2 and not candidate["evidence"]:
        return "sparse-strong"
    return None


def golden_pairs() -> list[dict[str, Any]]:
    """Return the frozen 120 candidate-job pairs with labels."""

    return [
        {
            "candidate": candidate,
            "job": job,
            "candidate_id": candidate["candidate_id"],
            "job_id": job["job_id"],
            "family": job["family"],
            "label": label_pair(candidate, job),
            "slice": {
                "experience": "fresh" if candidate["seniority"] == "fresh" else "experienced",
                "resume_length": "sparse" if not candidate["evidence"] else "detailed",
                "hard_negative": hard_negative_type(candidate, job),
            },
        }
        for candidate in CANDIDATES
        for job in JOBS
    ]


def keyword_score(candidate: dict[str, Any], job: dict[str, Any]) -> float:
    """Keyword-only baseline: normalised skill overlap, no text signal.

    The brief weights are renormalised over the two skill components
    so the baseline also lives in [0, 1] and the comparison isolates
    the TF-IDF term instead of a scale difference.
    """

    breakdown = score_breakdown(candidate, job, text_similarity=0.0)[
        "score_breakdown"
    ]
    return (
        0.55 * breakdown["skill_overlap_ratio"]
        + 0.30 * breakdown["nice_to_have_ratio"]
    ) / 0.85


def _metrics(
    ranked_job_ids: list[str], labels: dict[str, int]
) -> tuple[float, float, float]:
    """Precision@5, Recall@10 and NDCG@10 for one ranking.

    Precision and recall treat label 2 or 3 as relevant. NDCG uses
    the Week 2 exponential gain, 2^label - 1, so ideal matches count
    more than merely strong matches.
    """

    relevant = {job_id for job_id, label in labels.items() if label >= 2}
    precision_at_5 = (
        sum(job_id in relevant for job_id in ranked_job_ids[:5]) / 5
    )
    recall_at_10 = (
        sum(job_id in relevant for job_id in ranked_job_ids[:10]) / len(relevant)
        if relevant
        else 0.0
    )
    dcg = sum(
        (2 ** labels[job_id] - 1) / math.log2(rank + 2)
        for rank, job_id in enumerate(ranked_job_ids[:10])
    )
    ideal = sorted(labels, key=lambda job_id: (-labels[job_id], job_id))[:10]
    ideal_dcg = sum(
        (2 ** labels[job_id] - 1) / math.log2(rank + 2)
        for rank, job_id in enumerate(ideal)
    )
    ndcg_at_10 = dcg / ideal_dcg if ideal_dcg else 0.0
    return precision_at_5, recall_at_10, ndcg_at_10


def load_golden_pairs(path: Path) -> list[dict[str, Any]]:
    """Load frozen pairs from JSONL; the file is the source of truth."""

    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate(path: Path | None = None) -> dict[str, Any]:
    """Run both rankers over the golden set and average the metrics.

    When a path is supplied, candidate/job inputs and labels are
    loaded from the frozen JSONL rather than regenerated in code.
    """

    pairs = load_golden_pairs(path) if path is not None else golden_pairs()
    candidates = {
        pair["candidate_id"]: pair["candidate"] for pair in pairs
    }
    jobs = {pair["job_id"]: pair["job"] for pair in pairs}
    candidate_list = [candidates[key] for key in sorted(candidates)]
    job_list = [jobs[key] for key in sorted(jobs)]
    labels_by_candidate: dict[str, dict[str, int]] = {}
    for pair in pairs:
        labels_by_candidate.setdefault(pair["candidate_id"], {})[
            pair["job_id"]
        ] = pair["label"]

    keyword_precision: list[float] = []
    keyword_recall: list[float] = []
    keyword_ndcg: list[float] = []
    hybrid_precision: list[float] = []
    hybrid_recall: list[float] = []
    hybrid_ndcg: list[float] = []
    per_candidate: list[dict[str, Any]] = []
    # One fitted ranker for every candidate: TF-IDF is fitted once on
    # the job corpus and reused, as the mentor hint requires.
    hybrid_ranker = HybridRanker(job_list)

    for candidate in candidate_list:
        labels = labels_by_candidate[candidate["candidate_id"]]

        keyword_ranked = [
            job["job_id"]
            for job in sorted(
                job_list,
                key=lambda job: (-keyword_score(candidate, job), job["job_id"]),
            )
        ]
        hybrid_ranked = [
            item["job_id"]
            for item in hybrid_ranker.rank(candidate, top_k=len(job_list))
        ]

        precision, recall, ndcg = _metrics(keyword_ranked, labels)
        keyword_precision.append(precision)
        keyword_recall.append(recall)
        keyword_ndcg.append(ndcg)
        keyword_result = {
            "precision_at_5": precision,
            "recall_at_10": recall,
            "ndcg_at_10": ndcg,
        }

        precision, recall, ndcg = _metrics(hybrid_ranked, labels)
        hybrid_precision.append(precision)
        hybrid_recall.append(recall)
        hybrid_ndcg.append(ndcg)
        per_candidate.append(
            {
                "candidate_id": candidate["candidate_id"],
                "seniority": candidate["seniority"],
                "relevant_jobs": sum(label >= 2 for label in labels.values()),
                "keyword": keyword_result,
                "hybrid": {
                    "precision_at_5": precision,
                    "recall_at_10": recall,
                    "ndcg_at_10": ndcg,
                },
            }
        )

    def average(values: list[float]) -> float:
        return sum(values) / len(values)

    hard_negative_counts: dict[str, int] = {}
    for pair in pairs:
        kind = pair.get("slice", {}).get("hard_negative")
        if kind:
            hard_negative_counts[kind] = hard_negative_counts.get(kind, 0) + 1
    slice_counts = {
        "fresh_pairs": sum(
            pair.get("slice", {}).get("experience") == "fresh" for pair in pairs
        ),
        "experienced_pairs": sum(
            pair.get("slice", {}).get("experience") == "experienced"
            for pair in pairs
        ),
        "sparse_pairs": sum(
            pair.get("slice", {}).get("resume_length") == "sparse"
            for pair in pairs
        ),
        "detailed_pairs": sum(
            pair.get("slice", {}).get("resume_length") == "detailed"
            for pair in pairs
        ),
        "hard_negatives": hard_negative_counts,
    }
    label_counts = {
        label: sum(pair["label"] == label for pair in pairs)
        for label in range(4)
    }
    return {
        "pairs": len(pairs),
        "candidates": len(candidate_list),
        "jobs": len(job_list),
        "label_counts": label_counts,
        "slice_counts": slice_counts,
        "averaging": "macro-average across candidates",
        "per_candidate": per_candidate,
        "keyword": {
            "precision_at_5": average(keyword_precision),
            "recall_at_10": average(keyword_recall),
            "ndcg_at_10": average(keyword_ndcg),
        },
        "hybrid": {
            "precision_at_5": average(hybrid_precision),
            "recall_at_10": average(hybrid_recall),
            "ndcg_at_10": average(hybrid_ndcg),
        },
    }


def golden_content() -> str:
    """Return the exact frozen JSONL content for the golden pairs.

    Each line contains the complete candidate and job inputs as well
    as the label, so the SHA-256 hash covers everything that can
    change the metrics, not only the pair identifiers.
    """

    lines = [
        json.dumps(pair, sort_keys=True, separators=(",", ":"))
        for pair in golden_pairs()
    ]
    return "\n".join(lines) + "\n"


def write_golden_set(path: Path) -> str:
    """Write the golden pairs as JSONL and return their SHA-256 hash.

    This is a deliberate freeze/regeneration step. Normal evaluation
    runs verify the existing file instead of overwriting it.
    """

    content = golden_content()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def verify_golden_set(path: Path) -> str:
    """Verify the frozen file matches the coded pairs; return its hash."""

    expected = golden_content()
    actual = path.read_text(encoding="utf-8")
    if actual != expected:
        raise ValueError(
            "Golden set file does not match the frozen evaluation inputs"
        )
    return hashlib.sha256(actual.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    golden_path = Path("data/evaluation/golden_v1.jsonl")
    digest = verify_golden_set(golden_path)
    result = evaluate(golden_path)
    print(json.dumps(result, indent=2, sort_keys=True))
    print(f"golden_sha256: {digest}")
