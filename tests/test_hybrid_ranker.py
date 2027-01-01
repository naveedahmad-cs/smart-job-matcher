"""Tests for the Week 3 hybrid ranker.

The first four tests map directly to the brief. The remaining tests
cover aliases, explanation fields, deterministic ordering and the
small semantic signal that separates hybrid ranking from keyword-only
ranking.
"""

from matching.hybrid_ranker import rank_jobs


def test_exact_match_ranks_first():
    candidate = {
        "skills": ["Python", "FastAPI", "SQL", "Pytest"],
        "resume_text": "Built and deployed a FastAPI REST service with SQL tests.",
    }
    jobs = [
        {
            "job_id": "frontend",
            "title": "Frontend Developer",
            "required_skills": ["JavaScript", "React", "CSS"],
            "preferred_skills": ["TypeScript"],
            "description": "Build React interfaces with JavaScript and CSS.",
        },
        {
            "job_id": "backend",
            "title": "Python Backend Developer",
            "required_skills": ["Python", "FastAPI", "SQL"],
            "preferred_skills": ["Pytest", "Docker"],
            "description": "Build FastAPI REST services backed by SQL.",
        },
    ]

    ranked = rank_jobs(candidate, jobs)

    assert ranked[0]["job_id"] == "backend"
    assert ranked[0]["match_reasons"]["matched_skills"] == [
        "Python",
        "FastAPI",
        "SQL",
    ]
    assert ranked[0]["match_reasons"]["missing_skills"] == []


def test_missing_required_skill_lowers_score():
    candidate = {"skills": ["Python", "SQL"], "resume_text": "Python SQL developer"}
    complete = {
        "job_id": "complete",
        "required_skills": ["Python", "SQL"],
        "preferred_skills": [],
        "description": "Python SQL role",
    }
    missing = {
        "job_id": "missing",
        "required_skills": ["Python", "SQL", "FastAPI"],
        "preferred_skills": [],
        "description": "Python SQL FastAPI role",
    }

    ranked = rank_jobs(candidate, [missing, complete])
    scores = {item["job_id"]: item["final_score"] for item in ranked}

    assert scores["complete"] > scores["missing"]
    missing_result = next(item for item in ranked if item["job_id"] == "missing")
    assert missing_result["match_reasons"]["missing_skills"] == ["FastAPI"]


def test_empty_skills_are_handled_gracefully():
    candidate = {"skills": [], "resume_text": ""}
    jobs = [
        {
            "job_id": "job-1",
            "title": "Data Analyst",
            "required_skills": ["SQL", "Excel"],
            "preferred_skills": ["Python"],
            "description": "Analyse business data with SQL and Excel.",
        }
    ]

    ranked = rank_jobs(candidate, jobs)

    assert len(ranked) == 1
    assert ranked[0]["final_score"] == 0.0
    assert ranked[0]["match_reasons"]["matched_skills"] == []
    assert ranked[0]["match_reasons"]["missing_skills"] == ["SQL", "Excel"]


def test_scores_stay_within_zero_and_one():
    candidate = {
        "skills": ["JS", "React", "CSS", "TypeScript"],
        "resume_text": "JavaScript React CSS TypeScript frontend developer",
    }
    jobs = [
        {
            "job_id": "exact",
            "required_skills": ["JavaScript", "React"],
            "preferred_skills": ["CSS", "TypeScript"],
            "description": "JavaScript React CSS TypeScript frontend developer",
        },
        {
            "job_id": "none",
            "required_skills": ["Java", "Spring"],
            "preferred_skills": ["Kubernetes"],
            "description": "Java Spring Kubernetes backend platform",
        },
    ]

    ranked = rank_jobs(candidate, jobs)

    assert all(0.0 <= item["final_score"] <= 1.0 for item in ranked)
    assert ranked[0]["final_score"] <= 1.0


def test_skill_aliases_match_through_week2_cleaner():
    candidate = {"skills": ["JS", "Postgres"], "resume_text": "JS and Postgres"}
    jobs = [
        {
            "job_id": "alias",
            "required_skills": ["JavaScript", "PostgreSQL"],
            "preferred_skills": [],
            "description": "JavaScript service with PostgreSQL",
        }
    ]

    ranked = rank_jobs(candidate, jobs)

    assert ranked[0]["match_reasons"]["matched_skills"] == [
        "JavaScript",
        "PostgreSQL",
    ]
    assert ranked[0]["score_breakdown"]["skill_overlap_ratio"] == 1.0


def test_match_reasons_include_one_line_explanation():
    candidate = {"skills": ["Python"], "resume_text": "Python developer"}
    jobs = [
        {
            "job_id": "job",
            "required_skills": ["Python", "FastAPI"],
            "preferred_skills": ["Docker"],
            "description": "Python FastAPI Docker",
        }
    ]

    reasons = rank_jobs(candidate, jobs)[0]["match_reasons"]

    assert reasons["matched_skills"] == ["Python"]
    assert reasons["missing_skills"] == ["FastAPI"]
    assert reasons["matched_nice_to_have_skills"] == []
    assert reasons["missing_nice_to_have_skills"] == ["Docker"]
    assert reasons["explanation"] == "Matches Python; missing FastAPI."


def test_top_k_and_empty_job_list():
    candidate = {"skills": ["Python"], "resume_text": "Python"}
    jobs = [
        {"job_id": str(index), "required_skills": ["Python"]}
        for index in range(5)
    ]

    assert len(rank_jobs(candidate, jobs, top_k=2)) == 2
    assert rank_jobs(candidate, [], top_k=10) == []
    assert rank_jobs(candidate, jobs, top_k=0) == []


def test_text_similarity_can_break_skill_ties():
    candidate = {
        "skills": ["Python", "SQL"],
        "resume_text": "Built payment APIs, authentication, billing workflows",
    }
    jobs = [
        {
            "job_id": "reporting",
            "required_skills": ["Python", "SQL"],
            "preferred_skills": [],
            "description": "Monthly reporting dashboards and spreadsheet exports",
        },
        {
            "job_id": "payments",
            "required_skills": ["Python", "SQL"],
            "preferred_skills": [],
            "description": "Payment APIs, authentication and billing workflows",
        },
    ]

    ranked = rank_jobs(candidate, jobs)

    assert ranked[0]["job_id"] == "payments"
    assert (
        ranked[0]["score_breakdown"]["text_similarity_cosine"]
        > ranked[1]["score_breakdown"]["text_similarity_cosine"]
    )


def test_ranking_is_deterministic_for_equal_scores():
    candidate = {"skills": [], "resume_text": ""}
    jobs = [
        {"job_id": "b", "title": "B", "required_skills": ["Python"]},
        {"job_id": "a", "title": "A", "required_skills": ["Python"]},
    ]

    first = rank_jobs(candidate, jobs)
    second = rank_jobs(candidate, list(reversed(jobs)))

    assert [item["job_id"] for item in first] == ["a", "b"]
    assert [item["job_id"] for item in second] == ["a", "b"]


def test_exact_brief_weights_are_applied():
    from matching.hybrid_ranker import score_breakdown

    candidate = {"skills": ["Python", "Docker"]}
    job = {
        "required_skills": ["Python", "FastAPI"],
        "preferred_skills": ["Docker", "AWS"],
    }

    result = score_breakdown(candidate, job, text_similarity=0.4)

    # 0.55 * 1/2 + 0.30 * 1/2 + 0.15 * 0.4 = 0.485
    assert result["final_score"] == 0.485
    assert result["score_breakdown"]["weights"] == {
        "required_skills": 0.55,
        "nice_to_have_skills": 0.30,
        "text_similarity": 0.15,
    }


def test_empty_requirement_lists_score_zero_for_that_component():
    from matching.hybrid_ranker import score_breakdown

    result = score_breakdown(
        {"skills": ["Python"]},
        {"required_skills": [], "preferred_skills": []},
        text_similarity=1.0,
    )

    assert result["final_score"] == 0.15
    assert result["match_reasons"]["explanation"] == (
        "No required skills were listed for this job."
    )


def test_schema_fallbacks_and_none_skills_are_safe():
    candidate = {"skills": [], "raw_skills": ["Python", None, "SQL"]}
    jobs = [
        {
            "title": "Backend Developer",
            "required_skills": [],
            "skills": ["Python", "SQL"],
            "preferred_skills": [],
        }
    ]

    ranked = rank_jobs(candidate, jobs)

    assert ranked[0]["job_id"] == 0
    assert ranked[0]["match_reasons"]["matched_skills"] == ["Python", "SQL"]
    assert ranked[0]["job"]["title"] == "Backend Developer"


def test_plain_skill_list_candidate_is_supported():
    ranked = rank_jobs(
        ["Python", "SQL"],
        [{"job_id": "job", "required_skills": ["Python", "SQL"]}],
    )

    assert ranked[0]["score_breakdown"]["skill_overlap_ratio"] == 1.0


def test_reusable_ranker_fits_tfidf_once_for_many_candidates(monkeypatch):
    import matching.hybrid_ranker as hybrid_ranker

    original = hybrid_ranker.TfidfVectorizer
    fits = {"count": 0}

    class CountingVectorizer(original):
        def fit_transform(self, raw_documents, y=None):
            fits["count"] += 1
            return super().fit_transform(raw_documents, y=y)

    monkeypatch.setattr(hybrid_ranker, "TfidfVectorizer", CountingVectorizer)
    jobs = [
        {
            "job_id": "api",
            "required_skills": ["Python"],
            "description": "payment authentication billing api",
        },
        {
            "job_id": "data",
            "required_skills": ["SQL"],
            "description": "reporting dashboards business trends",
        },
    ]
    ranker = hybrid_ranker.HybridRanker(jobs)
    ranker.rank({"skills": ["Python"], "resume_text": "payment api"})
    ranker.rank({"skills": ["SQL"], "resume_text": "reporting dashboards"})

    assert fits["count"] == 1


def test_evaluation_metrics_and_golden_hash_are_reproducible():
    from pathlib import Path

    from matching.evaluation import evaluate, verify_golden_set

    result = evaluate(Path("data/evaluation/golden_v1.jsonl"))

    assert result["pairs"] == 120
    assert result["label_counts"] == {0: 65, 1: 21, 2: 28, 3: 6}
    assert round(result["keyword"]["precision_at_5"], 3) == 0.767
    assert round(result["hybrid"]["precision_at_5"], 3) == 0.733
    assert round(result["keyword"]["recall_at_10"], 3) == 0.944
    assert round(result["hybrid"]["recall_at_10"], 3) == 0.944
    assert round(result["keyword"]["ndcg_at_10"], 3) == 0.930
    assert round(result["hybrid"]["ndcg_at_10"], 3) == 0.940
    assert result["slice_counts"]["fresh_pairs"] == 20
    assert result["slice_counts"]["sparse_pairs"] == 20
    assert result["slice_counts"]["hard_negatives"] == {
        "wrong-stack": 42,
        "seniority-gap": 18,
        "sparse-strong": 5,
    }
    assert verify_golden_set(Path("data/evaluation/golden_v1.jsonl")) == (
        "e699d79a2e817fadea693a75d7322286dbd5c7c0cbf01748252d244366f5bb07"
    )


def test_required_skill_is_not_double_counted_as_nice_to_have():
    from matching.hybrid_ranker import score_breakdown

    result = score_breakdown(
        {"skills": ["Python"]},
        {"required_skills": ["Python"], "preferred_skills": ["Python", "Docker"]},
        text_similarity=0.0,
    )

    assert result["match_reasons"]["matched_nice_to_have_skills"] == []
    assert result["match_reasons"]["missing_nice_to_have_skills"] == ["Docker"]
    assert result["final_score"] == 0.55


def test_ndcg_uses_exponential_gain_and_rank_discount():
    import math

    from matching.evaluation import _metrics

    labels = {"ideal": 3, "strong": 2, "adjacent": 1, "wrong": 0}
    _, _, ndcg = _metrics(["strong", "ideal", "adjacent", "wrong"], labels)
    expected = (
        (2**2 - 1) / math.log2(2) + (2**3 - 1) / math.log2(3)
        + (2**1 - 1) / math.log2(4)
    ) / (
        (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
        + (2**1 - 1) / math.log2(4)
    )

    assert ndcg == expected
