from matcher.requirements_extractor import extract_requirements


def test_extracts_bullets_sentences_and_preferred_tags():
    requirements = extract_requirements(
        "About the company\nWe are a leading team building software.\n"
        "Requirements:\n- 5+ years of Python experience. Must know SQL.\n"
        "- Nice to have: experience with AWS\n"
        "Salary: $100,000?$130,000 plus health insurance."
    )
    assert [item.text for item in requirements] == [
        "5+ years of Python experience.",
        "Must know SQL.",
        "Nice to have: experience with AWS",
    ]
    assert [item.kind for item in requirements] == ["Required", "Required", "Preferred"]


def test_defaults_unqualified_requirement_to_required_and_deduplicates():
    requirements = extract_requirements("Use Git and Linux\nUse Git and Linux")
    assert len(requirements) == 1
    assert requirements[0].kind == "Required"


def test_ignores_benefit_sentences_but_keeps_adjacent_requirements():
    requirements = extract_requirements(
        "Build APIs with Python. Benefits include paid time off. Communicate with stakeholders."
    )
    assert [item.text for item in requirements] == [
        "Build APIs with Python.",
        "Communicate with stakeholders.",
    ]


def test_skips_role_titles_company_introductions_and_benefits():
    requirements = extract_requirements(
        "Data Analyst\nWe are a growing software team helping customers.\n"
        "Join a collaborative product team building reliable services.\n"
        "Build dashboards with Tableau.\nBenefits include paid vacation and medical coverage."
    )
    assert [item.text for item in requirements] == ["Build dashboards with Tableau."]
