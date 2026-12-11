import json
from pathlib import Path

from matcher.skills import analyze_skill_gaps, find_skills


CATALOG = json.loads((Path(__file__).parents[1] / "data" / "skills.json").read_text(encoding="utf-8"))


def test_catalog_contains_at_least_150_skills():
    assert len(CATALOG) >= 150
    assert all(skill.get("name") and skill.get("category") for skill in CATALOG)


def test_aliases_are_case_insensitive_and_do_not_confuse_languages():
    found = find_skills("Built a UI with JS and Java; also used C++ and C#.", CATALOG)
    assert "JavaScript" in found
    assert "Java" in found
    assert "C++" in found
    assert "C#" in found
    assert "C" not in found


def test_c_does_not_match_cplusplus_or_csharp():
    assert "C" not in find_skills("C++ C#", CATALOG)
    assert "C" in find_skills("Worked in C.", CATALOG)


def test_skill_gaps_are_grouped_by_category():
    matched, missing = analyze_skill_gaps(
        "Python and pandas", "Python, pandas, SQL and Tableau required", CATALOG
    )
    assert matched["Languages"] == ["Python"]
    assert matched["Data & analytics"] == ["pandas"]
    assert missing["Languages"] == ["SQL"]
    assert missing["Data & analytics"] == ["Tableau"]
