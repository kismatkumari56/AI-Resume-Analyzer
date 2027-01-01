"""Offline regressions for alternatives in job descriptions (issue #215)."""

import io
from unittest.mock import patch

import pytest
from fpdf import FPDF

from analyzer.jd_parser import parse_job_description
from analyzer.job_matcher import match_resume_to_job
from analyzer.learning_planner import build_learning_plan
from analyzer.nlp.tfidf_model import TFIDFModel


@pytest.fixture
def no_embeddings():
    with patch("analyzer.semantic_matcher.get_embedding_model", return_value=None):
        yield


def group(*options, minimum=1, level="required"):
    return {"level": level, "options": list(options), "minimum": minimum}


LANGUAGE = group("Python", "Java")
TWO_OF_THREE = group("Python", "Java", "SQL", minimum=2)


def assert_coverage(result, jd, score, direct, total, required, preferred):
    assert result["keyword_match_percentage"] == score
    assert result["exact_matching_count"] == result["total_matching"] == direct
    assert result["total_required"] == total
    assert result["missing_required_skills"] == required
    assert result["missing_preferred_skills"] == preferred
    gaps = sorted(required + preferred, key=str.lower)
    assert result["missing_skills"] == gaps
    groups = result["requirement_groups"]
    assert sum(g["remaining"] for g in groups) == total - direct
    assert sorted((g["gap"] for g in groups if g["gap"]), key=str.lower) == gaps

    plan = build_learning_plan(result["missing_skills"], job_description=jd)
    assert plan["has_gaps"] == bool(gaps)
    assert [item["skill"] for item in plan["prioritized_skills"]] == gaps
    if not gaps:
        assert plan["weeks"] == []
        assert plan["total_estimated_hours"] == 0


@pytest.mark.parametrize("skills, requirement, groups, score, direct, total, gaps", [
    pytest.param(["Python"], "Python or Java", [LANGUAGE], 100, 1, 1, [], id="A1"),
    pytest.param(["Java"], "Python OR Java", [LANGUAGE], 100, 1, 1, [], id="A2"),
    pytest.param(["Python", "Java"], "Python or Java", [LANGUAGE], 100, 1, 1, [], id="A3"),
    pytest.param([], "Python or Java", [LANGUAGE], 0, 0, 1, ["Python or Java"], id="A4"),
    pytest.param(["Python"], "Python and Java", [group("Python"), group("Java")],
                 50, 1, 2, ["Java"], id="A5"),
    pytest.param(["SQL", "Python"], "SQL and (Python or Java)", [group("SQL"), LANGUAGE],
                 100, 2, 2, [], id="A6"),
    pytest.param(["Java", "Python"], "(Python or Java) and SQL", [LANGUAGE, group("SQL")],
                 50, 1, 2, ["SQL"], id="A7"),
    pytest.param(["Python", "SQL"], "At least two of Python, Java, SQL", [TWO_OF_THREE],
                 100, 2, 2, [], id="A8"),
    pytest.param(["Python"], "At least two of Python, Java, SQL", [TWO_OF_THREE],
                 50, 1, 2, ["Java or SQL"], id="A9"),
    pytest.param([], "Any 2 of Git, Docker, AWS", [group("Git", "Docker", "AWS", minimum=2)],
                 0, 0, 2, ["2 of Git, Docker, AWS"], id="A10"),
    pytest.param(["JS", "JavaScript"], "At least 2 of JS, JavaScript, Python, SQL",
                 [group("JavaScript", "Python", "SQL", minimum=2)],
                 50, 1, 2, ["Python or SQL"], id="A11"),
    (["Git", "Docker"], "at least two of AWS, Docker, Git",
     [group("AWS", "Docker", "Git", minimum=2)], 100, 2, 2, []),
    (["Git"], "Any 2 of AWS, Docker, and Git",
     [group("AWS", "Docker", "Git", minimum=2)], 50, 1, 2, ["AWS or Docker"]),
    (["ReactJS"], "one of React, Angular, or Vue",
     [group("React", "Angular", "Vue")], 100, 1, 1, []),
    (["K8s"], "Kubernetes or Docker", [group("Kubernetes", "Docker")], 100, 1, 1, []),
    (["C#"], "C++ or C#", [group("C++", "C#")], 100, 1, 1, []),
    (["CI/CD"], "CI/CD or Terraform", [group("CI/CD", "Terraform")], 100, 1, 1, []),
    (["FastAPI"], "Node.js or FastAPI", [group("Node.js", "FastAPI")], 100, 1, 1, []),
    (["Python", "Java"], "(pYthOn Or java) AND (SQL or Git)",
     [LANGUAGE, group("SQL", "Git")], 50, 1, 2, ["SQL or Git"]),
])
def test_keyword_coverage_and_plan(no_embeddings, skills, requirement, groups,
                                   score, direct, total, gaps):
    jd = "Required: " + requirement
    assert parse_job_description(jd)["requirement_groups"] == groups
    result = match_resume_to_job(skills, jd)
    assert_coverage(result, jd, score, direct, total, gaps, [])


@pytest.mark.parametrize("separator", ["\n", ". "], ids=["separate", "inline"])
@pytest.mark.parametrize("skills, preferred, expected_group, percent, direct, total, gap", [
    pytest.param(["Java", "SQL"], "At least 2 of Git, Docker, SQL",
                 group("Git", "Docker", "SQL", level="preferred", minimum=2),
                 75, 2, 3, "Git or Docker", id="A12"),
    pytest.param(["Python"], "SQL or Git", group("SQL", "Git", level="preferred"),
                 67, 1, 2, "SQL or Git", id="A13"),
])
def test_mixed_priorities(no_embeddings, separator, skills, preferred, expected_group,
                          percent, direct, total, gap):
    jd = f"Required: Python or Java{separator}Preferred: {preferred}"
    result = match_resume_to_job(skills, jd)
    assert_coverage(result, jd, percent, direct, total, [], [gap])
    assert parse_job_description(jd)["requirement_groups"] == [LANGUAGE, expected_group]


def test_distinct_choices_repeated_in_reverse_order_count_once(no_embeddings):
    jd = "Python or Java\nJava or Python\nRequired: SQL"
    assert parse_job_description(jd)["requirement_groups"] == [LANGUAGE, group("SQL")]
    result = match_resume_to_job(["Python", "Java"], jd)
    assert_coverage(result, jd, 50, 1, 2, ["SQL"], [])


def test_heading_scope_keeps_bullets_and_metadata_with_their_section():
    jd = (
        "Senior Engineer\nPreferred: Node.js or Express.js\n"
        "- React.js or Vue.js\n- Master's degree in Computer Science\n"
        "Benefits: AWS or Azure\n- Docker or Git\n"
        "Required: At least 3 years of experience with Python and SQL\n"
        "- C++ or C#"
    )
    parsed = parse_job_description(jd)
    assert parsed["requirement_groups"] == [
        group("Node.js", "Express", level="preferred"),
        group("React", "Vue", level="preferred"),
        group("Python"), group("SQL"), group("C++", "C#"),
    ]
    assert parsed["preferred_skills"] == ["Express", "Node.js", "React", "Vue"]
    assert parsed["required_skills"] == ["C#", "C++", "Python", "SQL"]
    assert parsed["min_experience_years"] == 3
    assert parsed["education_requirements"] == ["Master's Degree in Computer Science (Preferred)"]
    assert parsed["seniority_level"] == "Senior"


@pytest.mark.parametrize("text", [
    "Required: Node.js or FastAPI. Git or SQL is a plus.",
    "Required: Node.js or FastAPI;Preferred: Git or SQL",
    "Required: Node.js or FastAPI Preferred skills: Git or SQL",
    "Required: Node.js or FastAPI, Nice-to-have: Git or SQL",
])
def test_independent_clauses_keep_their_own_priority(text):
    assert parse_job_description(text)["requirement_groups"] == [
        group("Node.js", "FastAPI"), group("Git", "SQL", level="preferred"),
    ]


def test_technical_alternatives_give_ambiguous_words_context():
    parsed = parse_job_description(
        "Must know Go or Rust. SQL or R is a plus. "
        "Express interest in the role. Go to market."
    )
    assert parsed["requirement_groups"] == [
        group("Go", "Rust"), group("SQL", "R", level="preferred"),
    ]


@pytest.mark.parametrize("text, expected", [
    ("Any 2 of JS, ECMAScript, Python3, SQL",
     [group("JavaScript", "Python", "SQL", minimum=2)]),
    ("One of C Sharp, C#, CPP, or Rust", [group("C#", "C++", "Rust")]),
    ("Google Cloud Platform or Microsoft Azure", [group("GCP", "Azure")]),
    ("Node JS, Node.js, and React JS", [group("Node.js"), group("React")]),
    ("SQL and one of Kubernetes, Docker, or Git",
     [group("SQL"), group("Kubernetes", "Docker", "Git")]),
    ("two of (Kube, Docker, Terraform) and CI/CD",
     [group("Kubernetes", "Docker", "Terraform", minimum=2), group("CI/CD")]),
    ("At least two of the following  skills: Git, Docker, and AWS",
     [group("Git", "Docker", "AWS", minimum=2)]),
    ("Two of Java, SQL, Git and (React or Vue)",
     [group("Java", "SQL", "Git", minimum=2), group("React", "Vue")]),
    ("(Git or Docker) and one of Python, Java", [group("Git", "Docker"), LANGUAGE]),
    ("One of Python, Java and (Git or Docker)", [LANGUAGE, group("Git", "Docker")]),
    ("(AWS or Azure), Linux, (C++ or C#)",
     [group("AWS", "Azure"), group("Linux"), group("C++", "C#")]),
    ("Redis, MongoDB, or PostgreSQL", [group("Redis", "MongoDB", "PostgreSQL")]),
    ("Git or Docker, Python or Java", [group("Git", "Docker"), LANGUAGE]),
    ("Python/Java and CI/CD", [group("Python"), group("Java"), group("CI/CD")]),
    ("Go to market. Plan C. Express interest in Foo.js.", []),
])
def test_skill_spans_and_explicit_lists(text, expected):
    parsed = parse_job_description(text)
    assert parsed["requirement_groups"] == expected
    names = {name for item in expected for name in item["options"]}
    assert parsed["all_skills"] == sorted(names, key=str.lower)


@pytest.mark.parametrize("text, expected", [
    ("Preferred: JS or Python\nRequired: Py or JavaScript",
     [group("JavaScript", "Python")]),
    ("One of AWS, Git, Docker\nAny 2 of Git, Docker, AWS",
     [group("AWS", "Git", "Docker", minimum=2)]),
    ("Python or Java\nTwo of Java, Python\nPY",
     [group("Python"), group("Java")]),
    ("Required: JS or Go\nPreferred: Go or ECMAScript\nRequired: JS",
     [group("JavaScript", "Go"), group("JavaScript")]),
    ("At least 2 of JS, JavaScript, SQL", [group("JavaScript"), group("SQL")]),
])
def test_duplicates_preserve_first_order_and_strongest_requirement(text, expected):
    parsed = parse_job_description(text)
    assert parsed["requirement_groups"] == expected
    assert parsed["preferred_skills"] == []


def test_preferred_groups_retain_lower_weight_and_ignore_boilerplate(no_embeddings):
    jd = ("Required: Python or Java\nPreferred qualifications\n"
          "At least 2 of Git, Docker, SQL\nBenefits\nAWS or Azure")
    result = match_resume_to_job(["Java", "SQL"], jd)
    assert_coverage(result, jd, 75, 2, 3, [], ["Git or Docker"])
    assert set(result["required_skills"]) == {"Python", "Java", "Git", "Docker", "SQL"}


@pytest.mark.parametrize("text, recognized", [
    ("SQL, Python, Java", ["SQL", "Python", "Java"]),
    ("SQL and Python and Java", ["SQL", "Python", "Java"]),
    ("Python or equivalent experience with Java", ["Python", "Java"]),
    ("Bachelor's degree or equivalent experience", []),
    ("At least 4 of Python, Java, SQL", ["Python", "Java", "SQL"]),
    ("At least 0 of Python, Java", ["Python", "Java"]),
    ("At least -1 of Python, Java, SQL", ["Python", "Java", "SQL"]),
    ("1.5 of Python or Java", ["Python", "Java"]),
    ("At least 3 of Python, Py, Java", ["Python", "Java"]),
    ("At least 2 years of Python and SQL", ["Python", "SQL"]),
    ("AWS or Azure or", ["AWS", "Azure"]),
    ("One of Python, Java,", ["Python", "Java"]),
    ("One of Python,, or Java", ["Python", "Java"]),
    ("One of Python, Java or", ["Python", "Java"]),
    ("One of UnknownTool, Python or Java", ["Python", "Java"]),
    ("One of Python, UnknownTool, Java or SQL", ["Python", "Java", "SQL"]),
    ("One of Python, Java and UnknownTool", ["Python", "Java"]),
    ("One of (Python, Java, UnknownTool)", ["Python", "Java"]),
    ("Python or Java or UnknownTool", ["Python", "Java"]),
    ("Any 2 of Python, Java, SQL, UnknownTool", ["Python", "Java", "SQL"]),
    ("One of Python, Java and SQL and Git", ["Python", "Java", "SQL", "Git"]),
    ("Python or Java and SQL", ["Python", "Java", "SQL"]),
    ("SQL and Python or Java", ["SQL", "Python", "Java"]),
    ("(Python or Java) or SQL", ["Python", "Java", "SQL"]),
    ("SQL and ((Python or Java))", ["SQL", "Python", "Java"]),
    ("SQL and (Python or Java", ["SQL", "Python", "Java"]),
    ("Python or Java)", ["Python", "Java"]),
    ("CI/CD", ["CI/CD"]),
    ("No technical requirements", []),
    ("", []),
    (None, []),
])
def test_fallback_preserves_independent_skills(text, recognized):
    parsed = parse_job_description(text)
    assert parsed["requirement_groups"] == [group(name) for name in recognized]
    assert parsed["required_skills"] == sorted(recognized, key=str.lower)
    assert parsed["all_skills"] == sorted(recognized, key=str.lower)


@pytest.mark.parametrize("text", [
    pytest.param("No experience with Java", id="A14"),
    "I plan to learn Java",
])
def test_unsubstantiated_claim_cannot_satisfy_choice(no_embeddings, text):
    jd = "Python or Java"
    result = match_resume_to_job(["Java"], jd, resume_text=text)
    assert_coverage(result, jd, 0, 0, 1, ["Python or Java"], [])
    assert result["requirement_groups"][0]["matched"] == []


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


def test_real_tfidf_preserves_keyword_and_similarity_scores(monkeypatch):
    # Use the actual offline model without changing the process-wide registry.
    monkeypatch.setattr("analyzer.semantic_matcher._MODEL", TFIDFModel())
    result = match_resume_to_job(
        ["Python"], "Required: Python or Java", resume_text="Skills\nPython"
    )
    assert result["semantic_status"] == "available"
    similarity = result["semantic_match_percentage"]
    assert 0 <= similarity <= 100
    assert result["match_percentage"] == round((100 + similarity) / 2)
    assert result["keyword_match_percentage"] == 100
    assert result["missing_skills"] == []


@pytest.fixture
def client(tmp_path, no_embeddings):
    from app import app

    with patch.dict(app.config, {
        "TESTING": True, "API_V1_RATE_LIMIT_ENABLED": False,
        "UPLOAD_FOLDER": str(tmp_path), "ROADMAP_DATABASE": str(tmp_path / "test.db"),
    }):
        yield app.test_client()


def sample_pdf(skills):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, f"Sample Applicant\nSkills\n{skills}\nProjects\nBuilt reports for a team.")
    return io.BytesIO(bytes(pdf.output())), "example.pdf"


@pytest.mark.parametrize("requirement, expected_score, advise_java", [
    ("Python or Java", 100, False),
    ("Python and Java", 50, True),
    ("Python or Java\nRequired: Java", 50, True),
])
def test_keyword_tips_distinguish_choices_from_independent_gaps(
        client, requirement, expected_score, advise_java):
    response = client.post("/api/v1/analyze", json={
        "resume_text": "Skills\nPython", "job_description": "Required: " + requirement,
    })
    assert response.status_code == 200
    data = response.get_json()["data"]
    assert data["job_match"]["keyword_match_percentage"] == expected_score
    keywords = data["keywords"]
    assert "Java" in [item["keyword"] for item in keywords["job_match"]["missing"]]
    assert any("Java" in tip for tip in keywords["tips"]) == advise_java


@pytest.mark.parametrize("skills, requirement, gap, matched", [
    pytest.param("SQL", "Python or Java", "Python or Java", [], id="A4"),
    pytest.param("Python", "At least two of Python, Java, SQL",
                 "Java or SQL", ["Python"], id="A9"),
])
def test_uploaded_resume_has_one_remaining_choice(client, skills, requirement, gap, matched):
    response = client.post("/api/analyze", data={
        "resume": sample_pdf(skills), "job_description": "Required: " + requirement,
    })
    assert response.status_code == 200
    data = response.get_json()
    choice, = data["job_match"]["requirement_groups"]
    assert choice["remaining"] == 1
    assert choice["matched"] == matched
    assert data["job_match"]["missing_skills"] == [gap]
    advice = data["keyword_analysis"]["tips"]
    assert sum(gap in tip for tip in advice) == 1
    assert not any(name in tip for name in matched for tip in advice)
    plan = data["report"]["learning_plan"]
    assert [item["skill"] for item in plan["prioritized_skills"]] == [gap]


def test_api_and_pdf_upload_agree_on_satisfied_choice(client):
    jd = "Required: SQL and (Python or Java)"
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
        "resume": sample_pdf("Python, SQL"), "job_description": jd,
    })
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    assert "Python or Java" in html
    assert "Met by Python" in html
    assert 'id="learningPlanCard"' not in html
    tips = html.split(">What to do</h3>", 1)[1].split("</section>", 1)[0]
    assert "Java" not in tips
