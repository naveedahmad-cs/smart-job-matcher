"""Tests for the synthetic dataset generator.

The most important test is reproducibility: two runs with seed=42 must
produce exactly the same dataset, record for record.
"""

import json
from datetime import date

from matcher.data_gen import generate_dataset, write_dataset


def test_seed_42_is_reproducible():
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=42)
    assert run1 == run2


def test_written_files_are_byte_identical(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_dataset(output_dir=first, seed=42)
    write_dataset(output_dir=second, seed=42)
    for name in ["candidates.jsonl", "jobs.jsonl", "outcomes.jsonl"]:
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_dataset_counts():
    dataset = generate_dataset(seed=42)
    assert len(dataset["candidates"]) == 300
    assert len(dataset["jobs"]) == 60
    assert len(dataset["outcomes"]) == 1200


def test_candidate_schema():
    dataset = generate_dataset(seed=42)
    for candidate in dataset["candidates"]:
        assert set(candidate) == {
            "candidate_id", "city", "years_exp", "raw_skills", "resume_text",
        }
        assert candidate["raw_skills"]
        assert candidate["resume_text"]


def test_job_schema():
    dataset = generate_dataset(seed=42)
    for job in dataset["jobs"]:
        assert set(job) == {
            "job_id", "title", "required_skills", "preferred_skills",
            "created_at",
        }
        assert job["required_skills"]
        date.fromisoformat(job["created_at"])


def test_outcome_schema_and_window():
    dataset = generate_dataset(seed=42)
    candidate_ids = {c["candidate_id"] for c in dataset["candidates"]}
    job_ids = {j["job_id"] for j in dataset["jobs"]}
    applied_dates = []
    for outcome in dataset["outcomes"]:
        assert set(outcome) == {
            "candidate_id", "job_id", "applied_at", "shortlisted",
        }
        assert outcome["candidate_id"] in candidate_ids
        assert outcome["job_id"] in job_ids
        assert outcome["shortlisted"] in (0, 1)
        applied_dates.append(date.fromisoformat(outcome["applied_at"]))
    # Applications span roughly six months.
    span_days = (max(applied_dates) - min(applied_dates)).days
    assert span_days >= 150


def test_realistic_messiness_is_present():
    dataset = generate_dataset(seed=42)
    all_skills = [
        skill
        for candidate in dataset["candidates"]
        for skill in candidate["raw_skills"]
    ]
    # Mixed casing and stray spaces should be common, not token.
    assert sum(1 for s in all_skills if s != s.strip()) >= 50
    assert sum(1 for s in all_skills if s == s.lower()) >= 100
    # Some fresh-graduate profiles are sparse.
    assert any(len(c["raw_skills"]) <= 3 and c["years_exp"] == 0
               for c in dataset["candidates"])


def test_jsonl_output_is_valid_json(tmp_path):
    counts = write_dataset(output_dir=tmp_path, seed=42)
    assert counts == {"candidates": 300, "jobs": 60, "outcomes": 1200}
    for name in ["candidates", "jobs", "outcomes"]:
        lines = (tmp_path / f"{name}.jsonl").read_text(
            encoding="utf-8").splitlines()
        assert len(lines) == counts[name]
        for line in lines:
            json.loads(line)


def test_ids_are_unique():
    dataset = generate_dataset(seed=42)
    candidate_ids = [c["candidate_id"] for c in dataset["candidates"]]
    job_ids = [j["job_id"] for j in dataset["jobs"]]
    assert len(set(candidate_ids)) == len(candidate_ids)
    assert len(set(job_ids)) == len(job_ids)


def test_no_duplicate_applications():
    dataset = generate_dataset(seed=42)
    pairs = [(o["candidate_id"], o["job_id"]) for o in dataset["outcomes"]]
    assert len(set(pairs)) == len(pairs) == 1200


def test_no_duplicate_skills_in_a_profile():
    from matcher.data_gen import _normalise

    dataset = generate_dataset(seed=42)
    for candidate in dataset["candidates"]:
        normalised = [_normalise(s) for s in candidate["raw_skills"]]
        assert len(set(normalised)) == len(normalised)
    for job in dataset["jobs"]:
        normalised = [_normalise(s) for s in job["required_skills"]]
        assert len(set(normalised)) == len(normalised)


def test_applications_not_before_job_created():
    dataset = generate_dataset(seed=42)
    created = {j["job_id"]: date.fromisoformat(j["created_at"])
               for j in dataset["jobs"]}
    for outcome in dataset["outcomes"]:
        applied = date.fromisoformat(outcome["applied_at"])
        assert applied >= created[outcome["job_id"]]


def test_aliases_actually_occur():
    dataset = generate_dataset(seed=42)
    all_skills = {
        skill.strip()
        for candidate in dataset["candidates"]
        for skill in candidate["raw_skills"]
    }
    job_skills = {
        skill.strip()
        for job in dataset["jobs"]
        for skill in job["required_skills"] + job["preferred_skills"]
    }
    everywhere = all_skills | job_skills
    for alias in ["NodeJS", "sklearn", "Postgres", "JS", "ML", "PowerBI"]:
        assert alias in everywhere, f"alias {alias} never occurs"


def test_resume_text_is_realistic():
    dataset = generate_dataset(seed=42)
    for candidate in dataset["candidates"]:
        assert "based in Remote" not in candidate["resume_text"]
        assert "1 years" not in candidate["resume_text"]


def test_committed_dataset_matches_generator():
    from pathlib import Path

    dataset = generate_dataset(seed=42)
    root = Path(__file__).resolve().parents[1]
    for name, rows in dataset.items():
        lines = (root / "data" / "synthetic" / f"{name}.jsonl").read_text(
            encoding="utf-8").splitlines()
        assert [json.loads(line) for line in lines] == rows


def test_applications_mostly_fit_experience():
    dataset = generate_dataset(seed=42)
    candidates = {c["candidate_id"]: c for c in dataset["candidates"]}
    jobs = {j["job_id"]: j for j in dataset["jobs"]}
    experienced_to_intern = sum(
        1 for o in dataset["outcomes"]
        if candidates[o["candidate_id"]]["years_exp"] >= 2
        and "Intern" in jobs[o["job_id"]]["title"]
    )
    fresh_to_senior = sum(
        1 for o in dataset["outcomes"]
        if candidates[o["candidate_id"]]["years_exp"] == 0
        and "Intern" not in jobs[o["job_id"]]["title"]
        and "Junior" not in jobs[o["job_id"]]["title"]
    )
    # A few unrealistic applications are realistic; hundreds are not.
    assert experienced_to_intern <= 25
    assert fresh_to_senior <= 25
