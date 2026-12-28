"""Tests for the resume parser, one test per checklist behaviour.

Checklist: case/whitespace normalization, synonym mapping, extraction
from a paragraph, no duplicates, non-skill words ignored, plus edge
cases (token boundaries, punctuation skills, empty input).
"""

from matcher.taxonomy.resume_parser import (
    SKILL_ALIASES,
    extract_skills,
    normalize_skill,
)


def test_normalizes_case_and_whitespace():
    assert normalize_skill("  python ") == "Python"
    assert normalize_skill("PYTHON") == "Python"
    assert normalize_skill("  Java   Script ") == "JavaScript"


def test_maps_synonyms_to_canonical_names():
    assert normalize_skill("JS") == "JavaScript"
    assert normalize_skill("Javascript") == "JavaScript"
    assert normalize_skill("Postgres") == "PostgreSQL"
    assert normalize_skill("sklearn") == "scikit-learn"
    assert normalize_skill("NodeJS") == "Node.js"
    assert normalize_skill("ML") == "Machine Learning"


def test_extracts_skills_from_paragraph():
    text = (
        "Data engineer with Python and SQL. Built ETL pipelines with "
        "Pandas, stored results in Postgres, and served models via "
        "FastAPI. Familiar with JS and React."
    )
    found = extract_skills(text)
    assert found == {"Python", "SQL", "ETL", "Pandas", "PostgreSQL",
                     "FastAPI", "JavaScript", "React"}


def test_returns_no_duplicates():
    found = extract_skills("Python, python, PYTHON, py, Python3")
    assert found == {"Python"}


def test_ignores_words_that_are_not_skills():
    found = extract_skills("Good teamwork, communication and cooking.")
    assert found == set()


def test_token_boundaries_avoid_false_positives():
    # "go" inside Google/good is not the Go language, and "java"
    # inside JavaScript is not Java.
    assert extract_skills("Google Analytics and good teamwork") == set()
    assert extract_skills("JavaScript developer") == {"JavaScript"}
    assert extract_skills("Java and JavaScript") == {"Java", "JavaScript"}


def test_punctuation_skills_match():
    found = extract_skills("C++, C# and .NET services with Node.js")
    assert found == {"C++", "C#", ".NET", "Node.js"}
    # Plain C is its own skill, distinct from C++ and C#.
    assert extract_skills("C programming") == {"C"}


def test_known_skills_restricts_extraction():
    text = "Python, SQL and React experience"
    assert extract_skills(text, known_skills=["Python", "SQL"]) == {
        "Python",
        "SQL",
    }


def test_empty_input_is_safe():
    assert normalize_skill("") == ""
    assert normalize_skill("   ") == ""
    assert extract_skills("") == set()
    assert extract_skills("   ") == set()


def test_unknown_skill_is_kept_not_dropped():
    assert normalize_skill("  cobol ") == "Cobol"


def test_alias_map_keys_are_normalized():
    # Every key must already be in lookup form, otherwise
    # normalize_skill could never find it.
    for spelling, canonical in SKILL_ALIASES.items():
        assert spelling == spelling.strip().lower()
        assert normalize_skill(spelling) == canonical


def test_ambiguous_english_words_are_not_extracted():
    # Ordinary English must not become skills in free text.
    text = "Rest of the team used spring planning and go to market."
    assert extract_skills(text) == set()
    # But normalize_skill still maps them when input is a skill.
    assert normalize_skill("go") == "Go"
    assert normalize_skill("ml") == "Machine Learning"


def test_hyphenated_and_versioned_forms():
    found = extract_skills("machine-learning with C++17, power-bi dashboards")
    assert found == {"Machine Learning", "C++", "Power BI"}


def test_longest_match_wins():
    assert extract_skills("Spring Boot apps") == {"Spring Boot"}


def test_known_skills_accepts_aliases():
    assert extract_skills("JS and Python", known_skills=["JS"]) == {
        "JavaScript"
    }


def test_capitalized_ambiguous_skills_extract():
    # Capitalized forms are skills; lowercase forms are English.
    assert extract_skills("Skilled in React, Node, Excel and Go") == {
        "React", "Node.js", "Excel", "Go",
    }
    assert extract_skills("react quickly and go to market") == set()


def test_normalize_versioned_and_punctuated_forms():
    assert normalize_skill("C++17") == "C++"
    assert normalize_skill("Python 3.11") == "Python"
    assert normalize_skill("(python)") == "Python"
    assert normalize_skill("machine_learning") == "Machine Learning"


def test_objective_c_is_its_own_skill():
    assert extract_skills("Objective-C and Swift") == {"Objective-C", "Swift"}
    assert normalize_skill("objective c") == "Objective-C"


def test_underscore_forms_extract():
    assert extract_skills("machine_learning and data_engineering") == {
        "Machine Learning", "Data Engineering",
    }
