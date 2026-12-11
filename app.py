"""Streamlit UI for the local, CPU-based Resume-Job Matcher."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

from matcher.parser import ResumeParseError, parse_resume
from matcher.requirements_extractor import Requirement, extract_requirements
from matcher.scorer import RequirementMatch, calculate_overall_score, score_requirements
from matcher.skills import analyze_skill_gaps

ROOT = Path(__file__).resolve().parent
SAMPLES = ROOT / "samples"
MODEL_NAME = "all-MiniLM-L6-v2"

st.set_page_config(page_title="Resume-Job Matcher", page_icon=":material/work:", layout="wide")


@st.cache_resource(show_spinner="Loading the local sentence model...", max_entries=1)
def load_model() -> SentenceTransformer:
    """Load one shared model on CPU; its first use downloads model weights."""
    return SentenceTransformer(MODEL_NAME, device="cpu")


@st.cache_data

def load_skill_catalog() -> list[dict[str, Any]]:
    with (ROOT / "data" / "skills.json").open(encoding="utf-8") as source:
        return json.load(source)


def render_skill_groups(groups: dict[str, list[str]], empty_message: str) -> None:
    if not groups:
        st.caption(empty_message)
        return
    for category in sorted(groups):
        st.markdown(f"**{category}**")
        st.write(", ".join(groups[category]))


def make_report_frame(matches: list[RequirementMatch]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Requirement": match.requirement,
                "Type": match.kind,
                "Best resume line": match.best_resume_line,
                "Similarity": round(match.similarity, 4),
                "Label": match.label,
            }
            for match in matches
        ],
        columns=["Requirement", "Type", "Best resume line", "Similarity", "Label"],
    )


def render_results(
    matches: list[RequirementMatch],
    matched_skills: dict[str, list[str]],
    missing_skills: dict[str, list[str]],
    matched_threshold: float,
    partial_threshold: float,
) -> None:
    if not matches:
        st.warning("No job requirements were found. Add role-specific requirements and try again.")
        return

    score = calculate_overall_score(matches)
    counts = {label: sum(match.label == label for match in matches) for label in ("Matched", "Partial", "Missing")}
    metric_cols = st.columns(4)
    metric_cols[0].metric("Estimated match", f"{score:.0f}%", border=True)
    metric_cols[1].metric("Matched", counts["Matched"], border=True)
    metric_cols[2].metric("Partial", counts["Partial"], border=True)
    metric_cols[3].metric("Missing", counts["Missing"], border=True)
    st.progress(score / 100, text=f"Weighted match estimate: {score:.1f}%")
    st.caption(
        f"Labels: Matched at least {matched_threshold:.2f}; Partial at least {partial_threshold:.2f}; "
        "otherwise Missing. Required items count twice as much as Preferred items."
    )

    frame = make_report_frame(matches)
    colors = {
        "Matched": "background-color: #dcfce7; color: #14532d; font-weight: 600",
        "Partial": "background-color: #fef3c7; color: #78350f; font-weight: 600",
        "Missing": "background-color: #fee2e2; color: #7f1d1d; font-weight: 600",
    }
    styled = frame.style.map(lambda value: colors.get(value, ""), subset=["Label"])
    st.dataframe(
        styled,
        hide_index=True,
        column_config={
            "Similarity": st.column_config.NumberColumn("Similarity", format="%.3f")
        },
        alt="Each job requirement with the closest supporting resume line and its match label",
    )
    st.download_button(
        "Download report as CSV",
        data=frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="resume_match_report.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    st.subheader("Skills in the job description")
    skill_cols = st.columns(2)
    with skill_cols[0]:
        st.markdown("**Matched skills**")
        render_skill_groups(matched_skills, "No catalog skills were found in both texts.")
    with skill_cols[1]:
        st.markdown("**Missing or not evidenced yet**")
        render_skill_groups(missing_skills, "No job-description skills are missing from the resume.")

    missing_matches = [match for match in matches if match.label == "Missing"]
    missing_names = sorted(name for values in missing_skills.values() for name in values)
    if missing_matches or missing_names:
        st.subheader("Honest ways to strengthen the resume")
        st.caption("Only add experience you can support. If an item is new to you, build it through a project or learning plan instead.")
        suggestions: list[str] = []
        for match in missing_matches[:8]:
            suggestions.append(
                f"For **{match.requirement}**: if you have related experience, add a specific, truthful example and its outcome. "
                "If not, consider a relevant practice project or training before listing it."
            )
        for skill in missing_names[:8]:
            suggestions.append(
                f"For **{skill}**: if you have used it, make the evidence easy to find; otherwise, consider a small project or course to build experience first."
            )
        for suggestion in suggestions:
            st.markdown(f"- {suggestion}")
    else:
        st.success("Every extracted requirement has at least partial evidence, and no catalog skill gaps were detected.")

    st.caption("This score is an estimate based on text similarity and is not a real ATS result or hiring recommendation.")


st.title("Resume-Job Matcher")
st.markdown("Compare a resume with a job description, see the closest supporting line, and identify gaps.")
st.info("Your resume is parsed in memory and is not saved to disk. The first analysis downloads the open-source model weights; matching then runs locally on CPU.")

with st.sidebar:
    st.header("Match settings")
    matched_threshold = st.slider("Matched threshold", 0.40, 0.90, 0.55, 0.01, help="Similarity at or above this value is labeled Matched.")
    partial_max = round(matched_threshold - 0.01, 2)
    partial_default = min(0.40, partial_max)
    partial_threshold = st.slider("Partial threshold", 0.10, partial_max, partial_default, 0.01, help="Similarity at or above this value (but below Matched) is labeled Partial.")
    st.caption("The model uses sentence embeddings from all-MiniLM-L6-v2.")

if "use_sample_resume" not in st.session_state:
    st.session_state["use_sample_resume"] = False
if "analysis_input" not in st.session_state:
    st.session_state["analysis_input"] = None

sample_jobs = {
    "Data analyst": SAMPLES / "job_description_data_analyst.txt",
    "Backend engineer": SAMPLES / "job_description_backend_engineer.txt",
}
sample_choice = st.selectbox("Sample job description", list(sample_jobs), key="sample_choice")
if st.button("Try sample", icon=":material/science:"):
    st.session_state["job_description_input"] = sample_jobs[sample_choice].read_text(encoding="utf-8")
    st.session_state["use_sample_resume"] = True
    st.session_state["analysis_input"] = None

with st.form("matcher_form"):
    uploaded_resume = st.file_uploader("Upload your resume (PDF, DOCX, or TXT; up to 5 MB)", type=["pdf", "docx", "txt"])
    job_description = st.text_area(
        "Paste the job description",
        key="job_description_input",
        height=240,
        placeholder="Paste the full job description here.",
    )
    submitted = st.form_submit_button("Analyze match", type="primary", icon=":material/search:")

if submitted:
    st.session_state["analysis_input"] = None
    st.session_state["current_matches"] = []
    if uploaded_resume is not None:
        resume_bytes = uploaded_resume.getvalue()
        resume_name = uploaded_resume.name
    elif st.session_state.get("use_sample_resume"):
        sample_resume = SAMPLES / "sample_resume.txt"
        resume_bytes = sample_resume.read_bytes()
        resume_name = sample_resume.name
    else:
        resume_bytes = b""
        resume_name = ""

    if not resume_bytes:
        st.error("Upload a resume or click Try sample before analyzing.", icon=":material/error:")
    if not job_description.strip():
        st.error("Paste a job description before analyzing.", icon=":material/error:")
    if resume_bytes and job_description.strip():
        try:
            resume_lines = parse_resume(resume_bytes, resume_name)
            requirements = extract_requirements(job_description)
            if not requirements:
                st.warning("No job requirements were found. Add role-specific requirements and submit again.")
            else:
                with st.spinner("Comparing resume evidence with job requirements..."):
                    model = load_model()
                    matches = score_requirements(
                        requirements,
                        resume_lines,
                        model,
                        matched_threshold=matched_threshold,
                        partial_threshold=partial_threshold,
                    )
                catalog = load_skill_catalog()
                matched_skills, missing_skills = analyze_skill_gaps(
                    "\n".join(resume_lines), job_description, catalog
                )
                st.session_state["analysis_input"] = {
                    "resume_lines": resume_lines,
                    "requirements": requirements,
                    "resume_text": "\n".join(resume_lines),
                    "job_description": job_description,
                    "matched_skills": matched_skills,
                    "missing_skills": missing_skills,
                }
                st.session_state["current_matches"] = matches
        except ResumeParseError as exc:
            st.error(str(exc), icon=":material/error:")
        except Exception as exc:
            st.error(
                f"The match could not be completed ({type(exc).__name__}): {exc}",
                icon=":material/error:",
            )

analysis_input = st.session_state.get("analysis_input")
if analysis_input:
    current_matches = st.session_state.get("current_matches", [])
    if submitted is False and current_matches:
        requirements = analysis_input["requirements"]
        with st.spinner("Updating labels for the selected thresholds..."):
            try:
                current_matches = score_requirements(
                    requirements,
                    analysis_input["resume_lines"],
                    load_model(),
                    matched_threshold=matched_threshold,
                    partial_threshold=partial_threshold,
                )
                st.session_state["current_matches"] = current_matches
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"Could not update the match labels: {exc}", icon=":material/error:")
    if current_matches:
        render_results(
            current_matches,
            analysis_input["matched_skills"],
            analysis_input["missing_skills"],
            matched_threshold,
            partial_threshold,
        )

st.caption("A best-line match is evidence to review, not proof of a qualification. Check every result before sharing your resume.")
