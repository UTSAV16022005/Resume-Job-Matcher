"""Semantic requirement matching and weighted match scoring."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np

from matcher.requirements_extractor import Requirement


class EmbeddingModel(Protocol):
    encode: Callable[..., Any]


@dataclass(frozen=True)
class RequirementMatch:
    requirement: str
    kind: str
    best_resume_line: str
    similarity: float
    label: str


def score_requirements(
    requirements: Sequence[Requirement],
    resume_lines: Sequence[str],
    model: EmbeddingModel,
    matched_threshold: float = 0.55,
    partial_threshold: float = 0.40,
) -> list[RequirementMatch]:
    """Embed requirements and resume lines, assigning each its nearest line."""
    if not 0.0 <= partial_threshold < matched_threshold <= 1.0:
        raise ValueError("Thresholds must satisfy 0 <= partial < matched <= 1.")
    if not requirements:
        return []
    if not resume_lines:
        return [
            RequirementMatch(item.text, item.kind, "", 0.0, "Missing")
            for item in requirements
        ]

    texts = [item.text for item in requirements] + list(resume_lines)
    vectors = np.asarray(
        model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=float,
    )
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError("The embedding model returned an invalid embedding matrix.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)
    similarities = normalized[: len(requirements)] @ normalized[len(requirements) :].T

    matches: list[RequirementMatch] = []
    for index, requirement in enumerate(requirements):
        best_index = int(np.argmax(similarities[index]))
        similarity = float(np.clip(similarities[index, best_index], -1.0, 1.0))
        if similarity >= matched_threshold:
            label = "Matched"
        elif similarity >= partial_threshold:
            label = "Partial"
        else:
            label = "Missing"
        matches.append(
            RequirementMatch(
                requirement=requirement.text,
                kind=requirement.kind,
                best_resume_line=resume_lines[best_index],
                similarity=similarity,
                label=label,
            )
        )
    return matches


def calculate_overall_score(matches: Sequence[RequirementMatch]) -> float:
    """Return the weighted score percentage: Required=2, Preferred=1."""
    if not matches:
        return 0.0
    points = {"Matched": 1.0, "Partial": 0.5, "Missing": 0.0}
    weighted_score = 0.0
    total_weight = 0.0
    for match in matches:
        weight = 2.0 if match.kind.casefold() == "required" else 1.0
        weighted_score += points.get(match.label, 0.0) * weight
        total_weight += weight
    return 100.0 * weighted_score / total_weight if total_weight else 0.0
