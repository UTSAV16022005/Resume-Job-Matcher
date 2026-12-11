"""Alias-aware, case-insensitive skill detection and gap grouping."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Iterable, Mapping


def _matches_alias(text: str, alias: str, canonical: str) -> bool:
    escaped = re.escape(alias.strip())
    if canonical.casefold() == "c" and alias.casefold() == "c":
        pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_+#])"
    else:
        pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None


def find_skills(text: str, catalog: Iterable[Mapping[str, Any]]) -> set[str]:
    """Return canonical skill names found with whole-token alias matching."""
    found: set[str] = set()
    for skill in catalog:
        name = str(skill["name"])
        aliases = [name, *skill.get("aliases", [])]
        if any(_matches_alias(text, str(alias), name) for alias in aliases if alias):
            found.add(name)
    return found


def analyze_skill_gaps(
    resume_text: str,
    job_description: str,
    catalog: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Return job skills grouped into matched and not-yet-evidenced categories."""
    skills = list(catalog)
    in_resume = find_skills(resume_text, skills)
    in_job = find_skills(job_description, skills)
    matched: dict[str, list[str]] = defaultdict(list)
    missing: dict[str, list[str]] = defaultdict(list)
    for skill in skills:
        name = str(skill["name"])
        if name not in in_job:
            continue
        destination = matched if name in in_resume else missing
        destination[str(skill["category"])].append(name)
    return dict(matched), dict(missing)
