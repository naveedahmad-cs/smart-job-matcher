"""Resume skill parser and cleaner.

Raw resumes spell the same skill many ways: "JS", "Javascript",
"java script", "  PYTHON ". The matching engine needs one canonical
form per skill, so this module does two jobs:

1. ``normalize_skill`` turns one raw skill string into its canonical
   display name (strip, lower-case, collapse whitespace, then look the
   result up in the synonym map).
2. ``extract_skills`` finds canonical skills inside free-form resume
   text. Matching uses token boundaries, so "go" inside "Google" or
   "good" is never mistaken for the Go programming language, while
   punctuation skills such as C++, C# and .NET still match.

``SKILL_ALIASES`` is the single source of truth for synonyms: every
known spelling maps to exactly one canonical name.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Synonym map: normalized spelling -> canonical display name.
# Keys are already stripped, lower-cased and single-spaced, which is
# exactly what normalize_skill produces before the lookup.
SKILL_ALIASES: dict[str, str] = {
    # Languages
    "python": "Python",
    "python3": "Python",
    "py": "Python",
    "javascript": "JavaScript",
    "java script": "JavaScript",
    "java-script": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "java": "Java",
    "c": "C",
    "objective-c": "Objective-C",
    "objective c": "Objective-C",
    "c++": "C++",
    "cpp": "C++",
    "c plus plus": "C++",
    "c#": "C#",
    "csharp": "C#",
    "c sharp": "C#",
    ".net": ".NET",
    "asp.net": ".NET",
    "asp net": ".NET",
    "dotnet": ".NET",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "php": "PHP",
    "ruby": "Ruby",
    "swift": "Swift",
    "kotlin": "Kotlin",
    "sql": "SQL",
    "html": "HTML",
    "html5": "HTML",
    "css": "CSS",
    "css3": "CSS",
    # Frameworks and libraries
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "vue": "Vue.js",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    "vue3": "Vue.js",
    "angular": "Angular",
    "angularjs": "Angular",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node js": "Node.js",
    "express": "Express",
    "expressjs": "Express",
    "django": "Django",
    "flask": "Flask",
    "fastapi": "FastAPI",
    "spring": "Spring",
    "spring boot": "Spring Boot",
    "laravel": "Laravel",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "keras": "Keras",
    # Data and databases
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "mysql": "MySQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "redis": "Redis",
    "sqlite": "SQLite",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "power bi": "Power BI",
    "power-bi": "Power BI",
    "powerbi": "Power BI",
    "tableau": "Tableau",
    "machine learning": "Machine Learning",
    "machine-learning": "Machine Learning",
    "ml": "Machine Learning",
    "deep learning": "Deep Learning",
    "deep-learning": "Deep Learning",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "data analysis": "Data Analysis",
    "data engineering": "Data Engineering",
    "etl": "ETL",
    # Tools and platforms
    "git": "Git",
    "github": "GitHub",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "aws": "AWS",
    "amazon web services": "AWS",
    "azure": "Azure",
    "gcp": "GCP",
    "google cloud": "GCP",
    "linux": "Linux",
    "rest api": "REST API",
    "restful api": "REST API",
    "restful": "REST API",
    "rest apis": "REST API",
    "rest-api": "REST API",
    "rest": "REST API",
    "ci/cd": "CI/CD",
    "ci cd": "CI/CD",
    "cicd": "CI/CD",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "databricks": "Databricks",
    "airflow": "Airflow",
    "apache airflow": "Airflow",
}

# Canonical names this parser knows about, used when the caller does
# not pass its own known_skills list.
KNOWN_SKILLS: frozenset[str] = frozenset(SKILL_ALIASES.values())

_WHITESPACE = re.compile(r"\s+")

# Bare spellings that are also ordinary English words. Kept for
# normalize_skill, excluded from default free-text extraction.
_AMBIGUOUS_IN_TEXT: frozenset[str] = frozenset({
    "rest", "ml", "node", "spring", "go", "react", "excel",
    "express", "swift", "rust", "py", "ts", "mongo", "spark",
})


def _clean(raw: str) -> str:
    """Strip, lower-case and collapse inner whitespace.

    This is the form used as a SKILL_ALIASES key, so "  Java   Script "
    and "java script" look up the same entry.
    """
    return _WHITESPACE.sub(" ", raw.strip().lower())


def normalize_skill(raw: str) -> str:
    """Return the canonical display name for one raw skill string.

    Case and whitespace are normalized first ("  python " -> "Python"),
    then synonyms map to one canonical name ("JS" -> "JavaScript",
    "Postgres" -> "PostgreSQL"). Unknown skills are returned cleaned
    and title-cased rather than dropped, so new skills stay visible
    for review instead of disappearing silently. Empty input returns
    an empty string.
    """
    if not raw or not raw.strip():
        return ""
    cleaned = _clean(raw).strip("()[]{}").rstrip(".,;:!?")
    if cleaned in SKILL_ALIASES:
        return SKILL_ALIASES[cleaned]
    # Underscored/hyphenated spellings: machine_learning, rest-api.
    spaced = cleaned.replace("_", " ").replace("-", " ")
    spaced = _WHITESPACE.sub(" ", spaced).strip()
    if spaced in SKILL_ALIASES:
        return SKILL_ALIASES[spaced]
    # Versioned forms: C++17, Python 3.11, React 18. Drop the trailing
    # version number and retry, so versions canonicalize too.
    unversioned = re.sub(r"[\s]*\d+(?:\.\d+)*$", "", cleaned)
    if unversioned in SKILL_ALIASES:
        return SKILL_ALIASES[unversioned]
    # Unknown skill: keep it, in a tidy display form.
    return cleaned.title()


def _boundary_pattern(spelling: str) -> re.Pattern[str]:
    """Regex matching one spelling only as a whole token.

    Lookarounds require a non-word character (or string edge) on both
    sides, which stops "go" matching inside "Google"/"good" and
    "java" matching inside "JavaScript". Punctuation that is part of
    the skill itself (C++, C#, .NET, Node.js) is escaped and kept, and
    the boundary checks still work around it. Multi-word spellings
    allow any run of whitespace between the words.
    """
    parts = [re.escape(word) for word in spelling.split(" ")]
    body = r"[\s_-]+".join(parts)
    if spelling in {"c++", "c#"}:
        # Resumes write C++17 / C#12: allow a version number suffix.
        body += r"(?:\d+)?"
    return re.compile(rf"(?<![\w+#.-]){body}(?![\w+#])", re.IGNORECASE)


# Precompiled once at import: extraction then costs one search per
# known spelling instead of recompiling patterns for every resume.
_PATTERNS: dict[str, re.Pattern[str]] = {
    spelling: _boundary_pattern(spelling) for spelling in SKILL_ALIASES
}


def _cased_pattern(spelling: str) -> re.Pattern[str]:
    """Case-sensitive pattern for ambiguous bare words.

    Accepts the capitalized and uppercase forms resumes use for skills
    (React, Go, Node, Spring, Excel, ML, REST) and rejects lowercase
    ordinary English (react, go, spring, rest).
    """
    if spelling in {"rest", "ml", "py", "ts"}:
        # Abbreviations: only the uppercase form is a skill. "Rest"
        # at a sentence start is still ordinary English.
        forms = {spelling.upper()}
    else:
        forms = {spelling.capitalize(), spelling.upper(), spelling.title()}
    body = "|".join(re.escape(form) for form in sorted(forms))
    return re.compile(rf"(?<![\w+#.-])(?:{body})(?![\w+#])")


_CASED_PATTERNS: dict[str, re.Pattern[str]] = {
    spelling: _cased_pattern(spelling) for spelling in _AMBIGUOUS_IN_TEXT
}


def extract_skills(
    text: str, known_skills: Iterable[str] | None = None
) -> set[str]:
    """Extract canonical skills from free-form resume text.

    Every known spelling is searched with token boundaries, matches
    are mapped through the synonym map, and results collect in a set,
    so duplicates disappear automatically ("Python, python, PYTHON"
    yields {"Python"}). Words that are not skills never match because
    only known spellings are searched. When ``known_skills`` is given,
    only those canonical skills are returned, which lets a caller
    restrict extraction to its own taxonomy. Empty text returns an
    empty set.
    """
    if not text or not text.strip():
        return set()

    allowed: set[str] | None = None
    if known_skills is not None:
        allowed = {normalize_skill(skill) for skill in known_skills}


    # Collect match spans, then accept longest first so "Spring Boot"
    # wins over the "Spring" inside it instead of double counting.
    matches: list[tuple[int, int, str]] = []
    for spelling, canonical in SKILL_ALIASES.items():
        if allowed is not None and canonical not in allowed:
            continue
        pattern = _PATTERNS[spelling]
        if allowed is None and spelling in _AMBIGUOUS_IN_TEXT:
            # Capitalized/uppercase forms are skills in a resume
            # ("React", "Go", "ML"); lowercase ones are English
            # ("react quickly", "go to market"). Match case-sensitively.
            pattern = _CASED_PATTERNS[spelling]
        for match in pattern.finditer(text):
            matches.append((match.start(), match.end(), canonical))

    found: set[str] = set()
    taken: list[tuple[int, int]] = []
    for start, end, canonical in sorted(
        matches, key=lambda item: item[1] - item[0], reverse=True
    ):
        if any(start < taken_end and end > taken_start
               for taken_start, taken_end in taken):
            continue
        taken.append((start, end))
        found.add(canonical)
    return found
