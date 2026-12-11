"""Extract concise job requirements and Required/Preferred tags."""

from __future__ import annotations

import re
from dataclasses import dataclass

_BULLET_PREFIX = re.compile(r"^\s*(?:[\u2022\u25cf\u25aa\u25e6\u2023\u2043\u2013\u2014*+\-]+|\d+[.)])\s*")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\s*;\s*|\s+[\u2022\u25cf\u25aa\u25e6\u2023\u2043]\s*")
_ROLE_TITLE = re.compile(
    r"^(?:(?:senior|staff|principal|junior|lead)\s+)?"
    r"(?:data|software|backend|front[- ]end|frontend|full[- ]stack|platform|machine learning|product|cloud|security|devops|qa|quality assurance)"
    r"(?:\s+[\w.+#/-]+){0,4}\s+(?:engineer|analyst|developer|scientist|manager|architect|designer|specialist)$",
    re.IGNORECASE,
)
_PREFERRED = re.compile(
    r"\b(preferred|preferably|nice[- ]to[- ]have|a plus|bonus|ideally|desirable|optional)\b",
    re.IGNORECASE,
)
_HEADING = re.compile(
    r"^(?:about(?:\s+us|\s+the\s+(?:company|role|team))?|"
    r"(?:job\s+)?description|job overview|the role|role overview|"
    r"what you will do|what you(?:\'|\u2019)?ll do|nice to have|preferred|responsibilities|qualifications|requirements|"
    r"required qualifications|preferred qualifications|what we offer|benefits|"
    r"compensation|salary|how to apply|our mission|who we are)\s*:?$",
    re.IGNORECASE,
)
_SKIP_INTRO = re.compile(
    r"^(?:at\s+[\w&.-]+,?\s+we are a|we are a (?:global|leading|fast-growing|growing|small|large)|"
    r"we're a (?:global|leading|fast-growing|growing|small|large)|join\s+(?:our|a|the)\s+(?:[\w-]+\s+){0,3}team|"
    r"our mission is|founded in \d{4})\b",
    re.IGNORECASE,
)
_SKIP_COMPENSATION = re.compile(
    r"\b(benefits?|salary|compensation|pay range|bonus structure|health insurance|"
    r"paid time off|pto|vacation days|401\s?\(?k\)?|dental insurance|vision insurance|"
    r"parental leave|employee benefits|equity package)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Requirement:
    text: str
    kind: str = "Required"


def _clean_candidate(value: str) -> str:
    value = _BULLET_PREFIX.sub("", value)
    return re.sub(r"\s+", " ", value).strip(" \t-")


def _ignore(value: str) -> bool:
    if not value or _HEADING.fullmatch(value) or _SKIP_INTRO.search(value):
        return True
    if _SKIP_COMPENSATION.search(value):
        return True
    if value.endswith(":") and len(value.split()) <= 7:
        return True
    return False


def extract_requirements(job_description: str) -> list[Requirement]:
    """Split job text into unique requirements, excluding headings and benefits."""
    found: list[Requirement] = []
    seen: set[str] = set()
    for raw_line in job_description.splitlines():
        line = _clean_candidate(raw_line)
        if not line or _HEADING.fullmatch(line) or _SKIP_INTRO.search(line):
            continue
        if not found and _ROLE_TITLE.fullmatch(line):
            continue
        for segment in _SENTENCE_SPLIT.split(line):
            candidate = _clean_candidate(segment)
            if _ignore(candidate):
                continue
            key = re.sub(r"\W+", " ", candidate.casefold()).strip()
            if not key or key in seen:
                continue
            seen.add(key)
            kind = "Preferred" if _PREFERRED.search(candidate) else "Required"
            found.append(Requirement(text=candidate, kind=kind))
    return found
