"""Offline regressions for alternatives in job descriptions (issue #215)."""

import io
from unittest.mock import patch

import pytest
from fpdf import FPDF

from analyzer.jd_parser import parse_job_description
from analyzer.job_matcher import match_resume_to_job
from analyzer.learning_planner import build_learning_plan


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("NLP_MODEL", "tfidf")
    with patch("analyzer.semantic_matcher.get_embedding_model", return_value=None):
        yield


@pytest.mark.parametrize("skills, requirement, score, missing", [
    (["Python"], "Python or Java", 100, []),
    (["Java"], "Python OR Java", 100, []),
    (["Python"], "Python and Java", 50, ["Java"]),
    ([], "Python or Java", 0, ["Python or Java"]),
    (["SQL", "Python"], "SQL and (Python or Java)", 100, []),
    (["SQL"], "SQL and (Python or Java)", 50, ["Python or Java"]),
    (["Java", "Python"], "(Python or Java) and SQL", 50, ["SQL"]),
    (["Git", "Docker"], "at least two of AWS, Docker, Git", 100, []),
    (["Git"], "Any 2 of AWS, Docker, and Git", 50, ["AWS or Docker"]),
    (["ReactJS"], "one of React, Angular, or Vue", 100, []),
    (["K8s"], "Kubernetes or Docker", 100, []),
    (["C#"], "C++ or C#", 100, []),
    (["CI/CD"], "CI/CD or Terraform", 100, []),
])
def test_keyword_coverage_and_plan(skills, requirement, score, missing):
    jd = "Required: " + requirement
    result = match_resume_to_job(skills, jd)
    assert result["keyword_match_percentage"] == score
    assert result["missing_required_skills"] == missing
    assert result["missing_skills"] == missing
    plan = build_learning_plan(result["missing_skills"], job_description=jd)
    assert [item["skill"] for item in plan["prioritized_skills"]] == missing


def test_duplicates_and_aliases_cannot_inflate_coverage():
    result = match_resume_to_job(
        ["JS", "JavaScript"], "At least 2 of JS, JavaScript, Python, SQL"
    )
    assert result["keyword_match_percentage"] == 50
    assert result["total_required"] == 2
    assert result["total_matching"] == 1
    assert result["missing_skills"] == ["Python or SQL"]


def test_distinct_choices_repeated_in_reverse_order_count_once():
    jd = "Python or Java\nJava or Python\nRequired: SQL"
    result = match_resume_to_job(["Python", "Java"], jd)
    assert result["total_matching"] == 1
    assert result["total_required"] == 2
    assert result["keyword_match_percentage"] == 50


def test_preferred_groups_retain_lower_weight_and_ignore_boilerplate():
    jd = ("Required: Python or Java\nPreferred qualifications\n"
          "At least 2 of Git, Docker, SQL\nBenefits\nAWS or Azure")
    result = match_resume_to_job(["Java", "SQL"], jd)
    assert result["keyword_match_percentage"] == 75
    assert result["missing_required_skills"] == []
    assert result["missing_preferred_skills"] == ["Git or Docker"]
    assert "AWS" not in result["required_skills"]


@pytest.mark.parametrize("text", [
    "SQL, Python, Java", "SQL and Python and Java",
    "Python or equivalent experience with Java", "At least 4 of Python, Java, SQL",
    "No technical requirements", "", None,
])
def test_no_choices_in_ambiguous_or_ordinary_lists(text):
    assert not any(len(g["options"]) > 1 for g in parse_job_description(text)["requirement_groups"])


def test_negated_claim_cannot_satisfy_choice():
    result = match_resume_to_job(["Java"], "Python or Java", resume_text="No experience with Java")
    assert result["total_matching"] == 0
    assert result["missing_skills"] == ["Python or Java"]


def test_semantic_matches_do_not_reuse_evidence_or_fill_an_already_met_choice():
    related = [
        {"required_skill": "Azure", "matched_skill": "AWS", "similarity": 80},
        {"required_skill": "GCP", "matched_skill": "AWS", "similarity": 75},
    ]
    with patch("analyzer.job_matcher.calculate_semantic_job_match",
               return_value={"semantically_related_skills": related}):
        full = match_resume_to_job(["AWS"], "AWS or Azure or GCP")
        partial = match_resume_to_job(["AWS"], "at least two of AWS, Azure, GCP")
        similar = match_resume_to_job(["AWS"], "Azure or GCP")
    assert full["keyword_match_percentage"] == 100
    assert full["semantically_related_skills"] == []
    assert partial["keyword_match_percentage"] == 50
    assert similar["keyword_match_percentage"] == 80
    assert similar["missing_skills"] == ["Azure or GCP"]


def test_api_and_pdf_upload_agree_on_satisfied_choice(tmp_path):
    from app import app

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, "Sample Applicant\nSkills\nPython, SQL\nProjects\nBuilt reports in SQL.")
    jd = "Required: SQL and (Python or Java)"
    with patch.dict(app.config, {
        "TESTING": True, "API_V1_RATE_LIMIT_ENABLED": False,
        "UPLOAD_FOLDER": str(tmp_path), "ROADMAP_DATABASE": str(tmp_path / "test.db"),
    }):
        client = app.test_client()
        response = client.post("/api/v1/match", json={
            "skills": ["SQL", "Python"], "job_description": jd,
        })
        assert response.status_code == 200
        match = response.get_json()["data"]
        assert match["keyword_match_percentage"] == 100
        assert match["missing_skills"] == []
        choice = next(g for g in match["requirement_groups"] if len(g["options"]) > 1)
        assert choice["matched"] == ["Python"]
        assert choice["remaining"] == 0
        page = client.post("/analyze", data={
            "resume": (io.BytesIO(bytes(pdf.output())), "example.pdf"),
            "job_description": jd,
        })
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "Python or Java" in html
    assert "Met by Python" in html
    assert 'id="learningPlanCard"' not in html
