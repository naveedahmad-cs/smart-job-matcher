"""Generate the synthetic dataset used by Smart Job Matcher.

The dataset is fully synthetic: no real candidates, companies, or resumes.
Generation is deterministic. Calling ``generate_dataset(seed=42)`` twice
returns exactly the same records, and writing them produces byte-identical
JSONL files, so any reviewer can reproduce the data with one command:

    python -m matcher.data_gen

That writes three files into ``data/synthetic/``:

- ``candidates.jsonl``  300 synthetic candidates
- ``jobs.jsonl``        60 synthetic job postings
- ``outcomes.jsonl``    1,200 synthetic application outcomes
"""

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

# Run from the repository root; generated files land in data/synthetic/.
DEFAULT_OUTPUT_DIR = Path("data") / "synthetic"

CITIES = ["Lahore", "Karachi", "Islamabad", "Faisalabad", "Rawalpindi", "Multan"]

# Canonical skill names. The messy variants below are applied on purpose so
# later weeks have realistic cleaning work to do.
SKILLS = [
    "Python", "SQL", "Pandas", "NumPy", "Excel", "Power BI", "Statistics",
    "Machine Learning", "scikit-learn", "FastAPI", "PostgreSQL", "MongoDB",
    "Git", "Docker", "JavaScript", "React", "Node.js", "HTML", "CSS",
    "ETL", "Data Warehousing", "REST API", "Communication",
    "Problem Solving", "Apache Spark", "Databricks", "AWS", "Azure",
    "Tableau", "Django", "Flask", "TypeScript", "Java", "C++", "Linux",
]

ALIASES = {
    "Node.js": ["Node.js", "NodeJS", "node.js"],
    "scikit-learn": ["scikit-learn", "sklearn", "Scikit-Learn"],
    "PostgreSQL": ["PostgreSQL", "Postgres", "postgresql"],
    "JavaScript": ["JavaScript", "Javascript", "JS"],
    "Machine Learning": ["Machine Learning", "machine learning", "ML"],
    "Power BI": ["Power BI", "PowerBI", "power bi"],
}

JOB_TITLES = [
    "Junior Data Analyst", "Data Analyst", "Associate Data Engineer",
    "Junior ML Engineer", "AI Intern", "Python Developer",
    "Backend Developer", "Business Intelligence Analyst",
    "Data Science Intern", "ETL Developer", "Junior Software Engineer",
    "Frontend Developer",
]

# Skills that belong together, so generated profiles look like real people
# instead of random skill soup.
ROLE_SKILLS = {
    "Junior Data Analyst": ["Python", "SQL", "Excel", "Pandas", "Statistics"],
    "Data Analyst": ["SQL", "Python", "Power BI", "Statistics", "Excel"],
    "Associate Data Engineer": ["Python", "SQL", "ETL", "Git", "PostgreSQL"],
    "Junior ML Engineer": ["Python", "Machine Learning", "scikit-learn", "SQL", "NumPy"],
    "AI Intern": ["Python", "Machine Learning", "Pandas", "Git", "Statistics"],
    "Python Developer": ["Python", "FastAPI", "SQL", "Git", "REST API"],
    "Backend Developer": ["Python", "PostgreSQL", "REST API", "Docker", "Linux"],
    "Business Intelligence Analyst": ["SQL", "Power BI", "Excel", "Tableau", "Communication"],
    "Data Science Intern": ["Python", "Pandas", "NumPy", "Statistics", "Machine Learning"],
    "ETL Developer": ["SQL", "ETL", "Python", "Data Warehousing", "PostgreSQL"],
    "Junior Software Engineer": ["JavaScript", "React", "Git", "HTML", "CSS"],
    "Frontend Developer": ["JavaScript", "React", "TypeScript", "HTML", "CSS"],
}

START_DATE = date(2026, 1, 1)


def _messy(skill: str, rng: random.Random) -> str:
    """Return a realistic messy variant of a skill name.

    Real resumes and job posts do not agree on casing or aliases, so the
    synthetic data should not either. Week 2 will normalise these.
    """
    variants = ALIASES.get(skill, [skill])
    value = rng.choice(variants)
    roll = rng.random()
    if roll < 0.15:
        value = value.lower()
    elif roll < 0.25:
        value = f" {value} "
    return value


def _pick_skills(rng: random.Random, base_skills, count: int):
    pool = list(base_skills)
    rng.shuffle(pool)
    chosen = pool[:count]
    if len(chosen) < count:
        extras = [s for s in SKILLS if s not in chosen]
        chosen.extend(rng.sample(extras, count - len(chosen)))
    return chosen


def _make_candidates(rng: random.Random, count: int = 300):
    candidates = []
    titles_by_experience = {
        0: ["AI Intern", "Data Science Intern", "Junior Data Analyst",
            "Junior ML Engineer", "Junior Software Engineer"],
        1: ["Junior Data Analyst", "Associate Data Engineer",
            "Junior ML Engineer", "Python Developer",
            "Junior Software Engineer", "Frontend Developer"],
        2: ["Data Analyst", "Associate Data Engineer", "Python Developer",
            "Backend Developer", "ETL Developer", "Frontend Developer"],
        3: ["Data Analyst", "Backend Developer", "ETL Developer",
            "Business Intelligence Analyst", "Python Developer"],
        4: ["Data Analyst", "Backend Developer", "ETL Developer",
            "Business Intelligence Analyst"],
        5: ["Data Analyst", "Backend Developer", "ETL Developer",
            "Business Intelligence Analyst"],
    }
    for index in range(1, count + 1):
        # Many fresh graduates, fewer experienced profiles.
        years_exp = rng.choices([0, 1, 2, 3, 4, 5],
                                 weights=[35, 25, 18, 12, 6, 4])[0]
        title = rng.choice(titles_by_experience[years_exp])
        # Sparse profiles: some candidates list only two or three skills.
        if rng.random() < 0.2:
            skill_count = rng.randint(2, 3)
        else:
            skill_count = rng.randint(4, 6) if years_exp == 0 else rng.randint(4, 8)
        skills = _pick_skills(rng, ROLE_SKILLS[title], skill_count)
        raw_skills = [_messy(skill, rng) for skill in skills]
        city = rng.choice(CITIES)
        skill_list = ", ".join(skills)
        if years_exp == 0:
            templates = [
                f"Fresh graduate based in {city} looking for a first role "
                f"as {'an' if title[0] in 'AEIOU' else 'a'} {title}. "
                f"Skills include {skill_list}. "
                "Built small data projects during university.",
                f"Recent computer science graduate from {city} applying "
                f"for {title} positions. Comfortable with {skill_list}.",
                f"Based in {city}. Final-year projects focused on "
                f"{skill_list}. Looking for a {title} opportunity.",
            ]
        else:
            year_word = "year" if years_exp == 1 else "years"
            templates = [
                f"Professional based in {city} with {years_exp} "
                f"{year_word} of experience, interested in {title} "
                f"roles. Skills include {skill_list}.",
                f"{city}-based candidate with {years_exp} {year_word} of "
                f"hands-on work using {skill_list}. Applying for "
                f"{title} roles.",
                f"Experience: {years_exp} {year_word}. Location: {city}. "
                f"Core skills: {skill_list}. Target role: {title}.",
            ]
        resume_text = rng.choice(templates)
        candidates.append({
            "candidate_id": f"CAND-{index:04d}",
            "city": city,
            "years_exp": years_exp,
            "raw_skills": raw_skills,
            "resume_text": resume_text,
        })
    return candidates


def _make_jobs(rng: random.Random, count: int = 60):
    jobs = []
    for index in range(1, count + 1):
        title = rng.choice(JOB_TITLES)
        required = _pick_skills(rng, ROLE_SKILLS[title], rng.randint(3, 5))
        preferred_pool = [s for s in SKILLS if s not in required]
        preferred = rng.sample(preferred_pool, rng.randint(1, 3))
        created = START_DATE + timedelta(days=rng.randint(0, 160))
        jobs.append({
            "job_id": f"JOB-{index:03d}",
            "title": title,
            "required_skills": [_messy(s, rng) for s in required],
            "preferred_skills": [_messy(s, rng) for s in preferred],
            "created_at": created.isoformat(),
        })
    return jobs


_CANONICAL = {}
for _canonical, _variants in ALIASES.items():
    for _variant in _variants:
        _CANONICAL[_variant.strip().lower()] = _canonical.strip().lower()


def _normalise(skill: str) -> str:
    """Canonical form of a skill, so aliases compare equal.

    "JS", "Javascript" and "JavaScript" are the same skill, and the
    shortlist logic must treat them that way.
    """
    value = skill.strip().lower()
    return _CANONICAL.get(value, value)


def _make_outcomes(rng: random.Random, candidates, jobs, count: int = 1200):
    # Every application is a unique (candidate, job) pair: nobody applies
    # to the same job twice with contradictory outcomes. Pairs are sampled
    # with weights so people mostly apply to roles that fit their
    # experience, with a few unrealistic applications mixed in, the way
    # real application data looks.
    def job_level(title: str) -> int:
        if "Intern" in title:
            return 0
        if "Junior" in title:
            return 1
        if "Associate" in title:
            return 2
        return 3

    def pair_weight(candidate, job) -> float:
        years = candidate["years_exp"]
        target = 0 if years == 0 else 1 if years == 1 else 2 if years == 2 else 3
        gap = abs(job_level(job["title"]) - target)
        return {0: 10.0, 1: 3.0, 2: 0.4}.get(gap, 0.1)

    scored_pairs = []
    for candidate in candidates:
        for job in jobs:
            weight = pair_weight(candidate, job)
            # Weighted sampling without replacement (Efraimidis-Spirakis):
            # a higher weight makes a pair more likely to rank in the top.
            key = rng.random() ** (1.0 / weight)
            scored_pairs.append((key, candidate, job))
    scored_pairs.sort(key=lambda item: item[0], reverse=True)
    chosen_pairs = [(c, j) for _, c, j in scored_pairs[:count]]
    outcomes = []
    for candidate, job in chosen_pairs:
        candidate_skills = {_normalise(s) for s in candidate["raw_skills"]}
        required = {_normalise(s) for s in job["required_skills"]}
        overlap = len(candidate_skills & required) / max(len(required), 1)
        # Better skill overlap means a higher shortlist chance, with some
        # randomness so the outcome is not a perfect rule.
        probability = 0.05 + 0.6 * overlap + 0.03 * min(candidate["years_exp"], 5)
        shortlisted = 1 if rng.random() < probability else 0
        job_created = date.fromisoformat(job["created_at"])
        applied = job_created + timedelta(days=rng.randint(0, 30))
        # Keep every application inside the six-month window.
        latest = START_DATE + timedelta(days=181)
        if applied > latest:
            applied = latest - timedelta(days=rng.randint(0, 10))
        outcomes.append({
            "candidate_id": candidate["candidate_id"],
            "job_id": job["job_id"],
            "applied_at": applied.isoformat(),
            "shortlisted": shortlisted,
        })
    outcomes.sort(key=lambda row: (row["applied_at"], row["candidate_id"],
                                   row["job_id"]))
    return outcomes


def generate_dataset(seed: int = 42) -> dict:
    """Return the full synthetic dataset for a given seed.

    The same seed always returns the same records, in the same order.
    """
    rng = random.Random(seed)
    candidates = _make_candidates(rng)
    jobs = _make_jobs(rng)
    outcomes = _make_outcomes(rng, candidates, jobs)
    return {"candidates": candidates, "jobs": jobs, "outcomes": outcomes}


def write_dataset(output_dir: Path = DEFAULT_OUTPUT_DIR, seed: int = 42) -> dict:
    """Generate the dataset and write it as JSONL files.

    Keys are sorted and line endings are fixed, so repeated runs with the
    same seed produce byte-identical files.
    """
    dataset = generate_dataset(seed=seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, rows in dataset.items():
        path = output_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True,
                                        ensure_ascii=False) + "\n")
        counts[name] = len(rows)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the Smart Job Matcher synthetic dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path,
                        default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    counts = write_dataset(output_dir=args.output_dir, seed=args.seed)
    for name, count in counts.items():
        print(f"{name}: {count}")
    print(f"Written to {args.output_dir}")


if __name__ == "__main__":
    main()
