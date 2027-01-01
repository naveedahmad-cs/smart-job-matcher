"""Hybrid keyword and semantic job matching.

The ranker deliberately keeps required skills in charge. Exact,
normalised skill overlap contributes most of the score, nice-to-have
skills contribute less, and TF-IDF text similarity is only a small
semantic signal. That ordering matters: a buzzword-heavy resume can
look textually similar to a job, but it should not outrank a candidate
who actually has the required stack.

Score formula from the Week 3 brief:

    final_score = 0.55 * skill_overlap_ratio
                + 0.30 * nice_to_have_ratio
                + 0.15 * text_similarity_cosine

Every result carries ``match_reasons`` so a recruiter can see which
required skills matched, which are missing, and why the job was
ranked where it was. Scores are always clipped to the range [0, 1].
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from matcher.taxonomy.resume_parser import normalize_skill

# Brief weights. They sum to 1.0, which is why a perfect skill match
# with perfect text similarity scores exactly 1.0 before clipping.
REQUIRED_WEIGHT = 0.55
NICE_TO_HAVE_WEIGHT = 0.30
TEXT_WEIGHT = 0.15


def _value(record: Any, *names: str, default: Any = None) -> Any:
    """Read the first present field from a dict or a simple object.

    The brief fixes the function signature but not one rigid input
    schema, so the ranker accepts the field names already used in
    this project (``raw_skills``, ``preferred_skills``) and the plain
    names a caller would naturally use (``skills``, ``nice_to_have``).
    """

    for name in names:
        if isinstance(record, Mapping):
            value = record.get(name)
        elif hasattr(record, name):
            value = getattr(record, name)
        else:
            continue
        # An empty first field should not hide a populated fallback
        # field such as raw_skills or preferred_skills.
        if value is not None and value != [] and value != "":
            return value
    return default


def _skill_list(value: Any) -> list[str]:
    """Return a clean list of skill strings from list or text input."""

    if value is None:
        return []
    if isinstance(value, str):
        # Accept comma/semicolon separated skill text as a convenience,
        # while keeping the normal list input as the primary contract.
        parts = value.replace(";", ",").split(",")
        return [part.strip() for part in parts if part.strip()]
    if isinstance(value, Iterable):
        return [
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        ]
    return [str(value).strip()]


def _candidate_skills(candidate: Any) -> list[str]:
    """Read candidate skills from a mapping/object or a plain list."""

    if isinstance(candidate, (list, tuple, set)):
        return _canonical_skills(list(candidate))
    return _canonical_skills(
        _value(candidate, "skills", "raw_skills", "candidate_skills", default=[])
    )


def _canonical_skills(value: Any) -> list[str]:
    """Normalise skills with the Week 2 cleaner and remove duplicates.

    Order is preserved so matched/missing explanations follow the
    order in which the job listed its requirements. Aliases such as
    JS/JavaScript and Postgres/PostgreSQL therefore count once and
    match each other.
    """

    seen: set[str] = set()
    canonical: list[str] = []
    for skill in _skill_list(value):
        name = normalize_skill(skill)
        key = name.casefold()
        if name and key not in seen:
            seen.add(key)
            canonical.append(name)
    return canonical


def _text(record: Any, *names: str) -> str:
    """Join the available free-text fields for TF-IDF similarity."""

    pieces: list[str] = []
    for name in names:
        value = _value(record, name, default="")
        if isinstance(value, str) and value.strip():
            pieces.append(value.strip())
    return " ".join(pieces)


def _candidate_text(candidate: Any) -> str:
    """Build candidate TF-IDF text from resume/context fields."""

    resume = _text(
        candidate,
        "resume_text",
        "resume",
        "profile",
        "summary",
        "text",
        "description",
    )
    # Skills already have their own score components. Keeping them out
    # of the TF-IDF text prevents double-counting exact keywords and
    # leaves this term to measure experience/context similarity.
    return resume


def _job_text(job: Any) -> str:
    """Build job TF-IDF text from title and description fields."""

    # As with candidate text, required/nice skills are scored above;
    # TF-IDF compares the job context with the resume context.
    return _text(job, "title", "description", "job_text", "text", "summary")


def _ratio(matched: int, total: int) -> float:
    """Return an overlap ratio, treating an empty requirement as 0.

    A job that lists no required skills gives no evidence of a skill
    match, so it should not receive free required-skill points. The
    same rule is used for nice-to-have skills.
    """

    return matched / total if total else 0.0


def _explanation(matched: Sequence[str], missing: Sequence[str]) -> str:
    """Write the one-line human explanation required by the brief."""

    if matched and not missing:
        return f"Matches all required skills: {', '.join(matched)}."
    if matched and missing:
        return (
            f"Matches {', '.join(matched)}; "
            f"missing {', '.join(missing)}."
        )
    if missing:
        return f"No required skills matched; missing {', '.join(missing)}."
    return "No required skills were listed for this job."


def score_breakdown(
    candidate: Any,
    job: Any,
    text_similarity: float = 0.0,
) -> dict[str, Any]:
    """Score one candidate-job pair and explain the result.

    ``rank_jobs`` is the public Week 3 API. This helper is also used
    by the offline evaluation so the report measures the same scoring
    logic that the ranker ships, rather than a copy of it.
    """

    candidate_skills = _candidate_skills(candidate)
    candidate_keys = {skill.casefold() for skill in candidate_skills}

    required = _canonical_skills(
        _value(
            job,
            "required_skills",
            "requirements",
            "must_have_skills",
            "skills",
            default=[],
        )
    )
    nice_to_have = _canonical_skills(
        _value(
            job,
            "nice_to_have_skills",
            "nice_to_have",
            "preferred_skills",
            "preferred",
            default=[],
        )
    )

    # A skill listed as both required and nice-to-have is required
    # evidence only; removing it from the nice list prevents the same
    # skill earning both score components.
    required_keys = {skill.casefold() for skill in required}
    nice_to_have = [
        skill for skill in nice_to_have if skill.casefold() not in required_keys
    ]

    matched = [skill for skill in required if skill.casefold() in candidate_keys]
    missing = [skill for skill in required if skill.casefold() not in candidate_keys]
    matched_nice = [
        skill for skill in nice_to_have if skill.casefold() in candidate_keys
    ]
    missing_nice = [
        skill for skill in nice_to_have if skill.casefold() not in candidate_keys
    ]

    skill_ratio = _ratio(len(matched), len(required))
    nice_ratio = _ratio(len(matched_nice), len(nice_to_have))
    text_score = float(max(0.0, min(1.0, text_similarity)))

    final_score = (
        REQUIRED_WEIGHT * skill_ratio
        + NICE_TO_HAVE_WEIGHT * nice_ratio
        + TEXT_WEIGHT * text_score
    )
    final_score = float(max(0.0, min(1.0, final_score)))

    return {
        "final_score": round(final_score, 6),
        "score_breakdown": {
            "skill_overlap_ratio": round(skill_ratio, 6),
            "nice_to_have_ratio": round(nice_ratio, 6),
            "text_similarity_cosine": round(text_score, 6),
            "weights": {
                "required_skills": REQUIRED_WEIGHT,
                "nice_to_have_skills": NICE_TO_HAVE_WEIGHT,
                "text_similarity": TEXT_WEIGHT,
            },
        },
        "match_reasons": {
            "matched_skills": matched,
            "missing_skills": missing,
            "matched_nice_to_have_skills": matched_nice,
            "missing_nice_to_have_skills": missing_nice,
            "explanation": _explanation(matched, missing),
        },
    }


class HybridRanker:
    """Reusable ranker with TF-IDF fitted once on a job corpus.

    Fitting once matters when many candidates are ranked against the
    same jobs: the vocabulary and inverse document frequencies stay
    fixed, so scores are comparable across candidates and the
    vectorizer is not refitted for every request.
    """

    def __init__(self, jobs: Sequence[Any]) -> None:
        self.jobs = list(jobs)
        self._job_texts = [_job_text(job) for job in self.jobs]
        self._vectorizer: TfidfVectorizer | None = None
        self._job_matrix = None
        if any(text.strip() for text in self._job_texts):
            vectorizer = TfidfVectorizer(sublinear_tf=True)
            try:
                self._job_matrix = vectorizer.fit_transform(self._job_texts)
                self._vectorizer = vectorizer
            except ValueError:
                self._vectorizer = None
                self._job_matrix = None

    def _similarities(self, candidate: Any) -> list[float]:
        candidate_text = _candidate_text(candidate)
        if (
            not candidate_text.strip()
            or self._vectorizer is None
            or self._job_matrix is None
        ):
            return [0.0] * len(self.jobs)
        candidate_vector = self._vectorizer.transform([candidate_text])
        similarities = cosine_similarity(candidate_vector, self._job_matrix)[0]
        return [float(max(0.0, min(1.0, value))) for value in similarities]

    def rank(self, candidate: Any, top_k: int = 10) -> list[dict[str, Any]]:
        """Rank this ranker's fitted job corpus for one candidate."""

        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer")
        if top_k <= 0 or not self.jobs:
            return []

        similarities = self._similarities(candidate)
        ranked: list[dict[str, Any]] = []
        for index, (job, similarity) in enumerate(
            zip(self.jobs, similarities, strict=True)
        ):
            result = score_breakdown(candidate, job, text_similarity=similarity)
            job_id = _value(job, "job_id", "id", default=index)
            title = _value(job, "title", "job_title", default=None)
            item: dict[str, Any] = {"job_id": job_id}
            if title is not None:
                item["title"] = title
            item.update(result)
            item["job"] = job
            ranked.append(item)

        ranked.sort(
            key=lambda item: (
                -item["final_score"],
                str(item.get("job_id", "")),
                str(item.get("title", "")),
            )
        )
        return ranked[:top_k]


def rank_jobs(candidate: Any, jobs: Sequence[Any], top_k: int = 10) -> list[dict[str, Any]]:
    """Rank jobs for one candidate with the hybrid scoring formula.

    Args:
        candidate: Mapping/object with ``skills`` or ``raw_skills`` and
            optionally ``resume_text``; a plain skill list also works.
        jobs: Job mappings/objects with ``required_skills``,
            ``preferred_skills`` or ``nice_to_have_skills``, and
            optionally ``title`` and ``description``.
        top_k: Maximum number of ranked jobs to return.

    Returns:
        A list of dictionaries sorted by descending ``final_score``.
        Each item keeps the job identifier/title/original job and
        includes ``final_score``, ``score_breakdown`` and
        ``match_reasons``. Ties are broken by job identifier/title so
        repeated runs return the same order. For many candidates
        against one job corpus, use ``HybridRanker`` so TF-IDF is
        fitted only once.
    """

    return HybridRanker(jobs).rank(candidate, top_k=top_k)
