import numpy as np
import pytest

from matcher.requirements_extractor import Requirement
from matcher.scorer import RequirementMatch, calculate_overall_score, score_requirements


class FakeModel:
    def __init__(self, vectors):
        self.vectors = vectors

    def encode(self, sentences, **kwargs):
        return np.array([self.vectors[text] for text in sentences], dtype=float)


def test_best_line_labels_thresholds_and_required_preferred_weights():
    vectors = {
        "Python experience": [1, 0],
        "Python developer": [1, 0],
        "Writing": [0, 1],
        "Wrote reports": [0.89302855, 0.45],
        "Preferred AWS": [0, -1],
        "No evidence": [-1, 0],
    }
    requirements = [Requirement("Python experience"), Requirement("Writing"), Requirement("Preferred AWS", "Preferred")]
    lines = ["Python developer", "Wrote reports", "No evidence"]
    matches = score_requirements(requirements, lines, FakeModel(vectors), 0.55, 0.40)
    assert matches[0].best_resume_line == "Python developer"
    assert matches[0].label == "Matched"
    assert matches[1].label == "Partial"
    assert matches[2].label == "Missing"
    assert calculate_overall_score(matches) == pytest.approx(60.0)


def test_empty_resume_marks_everything_missing():
    result = score_requirements([Requirement("Python")], [], FakeModel({}))
    assert result[0].label == "Missing"
    assert result[0].best_resume_line == ""
    assert calculate_overall_score(result) == 0


def test_invalid_threshold_order_is_rejected():
    with pytest.raises(ValueError, match="Thresholds"):
        score_requirements([Requirement("one")], ["line"], FakeModel({}), 0.4, 0.4)


def test_score_weights_required_twice_preferred():
    matches = [
        RequirementMatch("a", "Required", "", 1, "Matched"),
        RequirementMatch("b", "Preferred", "", 0, "Missing"),
    ]
    assert calculate_overall_score(matches) == pytest.approx(200 / 3)
