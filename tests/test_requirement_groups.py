"""Offline regressions for alternatives in job descriptions (issue #215)."""

import io
import json
import re
from html import unescape
from unittest.mock import patch

import pytest
from docx import Document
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


@pytest.mark.parametrize("prefix", ["At most two of", "Up to 2 of", "A maximum of 2 of",
                                    "No more than two of"])
def test_upper_limits_do_not_create_mandatory_skills(no_embeddings, prefix):
    jd = f"Required: Git. List {prefix} Python, Java, SQL."
    result = match_resume_to_job(["Git"], jd)
    assert result["total_required"] == 1
    assert result["keyword_match_percentage"] == 100
    assert result["missing_skills"] == []


@pytest.mark.parametrize("prefix", ["Two or more of", "2+ of", "No fewer than two of"])
def test_explicit_minimum_phrasing(prefix):
    parsed = parse_job_description(f"{prefix} Python, Java, SQL")
    assert parsed["requirement_groups"] == [TWO_OF_THREE]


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


@pytest.mark.parametrize("jd, present", [
    (None, False), ("  ", False), ("No technical requirements", True),
])
def test_empty_results_have_consistent_choice_and_count_fields(jd, present):
    with patch("analyzer.job_matcher.calculate_semantic_job_match") as semantic:
        result = match_resume_to_job(["Python"], jd)
    semantic.assert_not_called()
    assert result["has_job_description"] is present
    assert result["has_choices"] is False
    assert result["requirement_groups"] == result["exact_matching_skills"] == []
    assert result["exact_matching_count"] == result["semantic_matching_count"] == 0
    assert result["total_matching"] == result["total_required"] == 0


@pytest.mark.parametrize("claim, alias, skill", [
    ("No experience with Py", "Py", "Python"),
    ("I plan to learn Kube", "Kube", "Kubernetes"),
    ("I could use psql", "psql", "PostgreSQL"),
    ("No experience with K8s", "K8s", "Kubernetes"),
    ("I could use Node.", "Node", "Node.js"),
    ("I might try Node.", "Node", "Node.js"),
    ("I have never tried R.", "R", "R"),
    ("I plan to learn Go. We go to market.", "Go", "Go"),
    ("I plan to learn C.", "C", "C"),
    ("No experience with C. Vitamin C.", "C", "C"),
])
def test_alias_exclusions_apply_to_both_sides_of_semantic_matches(claim, alias, skill):
    # Even a provider returning excluded evidence must not restore it.
    rows = [
        {"required_skill": skill, "matched_skill": "Git", "similarity": 90},
        {"required_skill": "Docker", "matched_skill": alias, "similarity": 95},
    ]
    with patch("analyzer.job_matcher.calculate_semantic_job_match",
               return_value={"semantically_related_skills": rows}) as semantic:
        result = match_resume_to_job(
            [skill, alias, "Git"], f"{skill} or Docker",
            resume_text=claim, resume_sections={"skills": claim},
        )
    sent = semantic.call_args.kwargs
    assert sent["resume_skills"] == ["Git"]
    assert sent["missing_skills"] == ["Docker"]
    assert alias not in sent["resume_text"].split(".")[0]
    assert alias not in sent["resume_sections"]["skills"].split(".")[0]
    assert result["matching_skills"] == result["semantically_related_skills"] == []
    assert result["keyword_match_percentage"] == 0
    assert result["missing_skills"] == [f"{skill} or Docker"]


def test_demonstrated_alias_wins_and_only_counts_once(no_embeddings):
    result = match_resume_to_job(
        ["Kube", "K8s", "Kubernetes"], "Two of K8s, Docker, Git",
        resume_text="No experience with Kubernetes. Later deployed Kube.",
    )
    assert result["matching_skills"] == ["Kubernetes"]
    assert result["keyword_match_percentage"] == 50
    assert result["missing_skills"] == ["Docker or Git"]


def test_skill_names_do_not_create_false_learning_cues(no_embeddings):
    result = match_resume_to_job(
        ["Go"], "Go or Rust", resume_text="Machine Learning developer who used Go."
    )
    assert result["matching_skills"] == ["Go"]
    assert result["keyword_match_percentage"] == 100


def test_surplus_evidence_is_listed_without_raising_the_requested_count(no_embeddings):
    result = match_resume_to_job(["C++", "CPP", "Java", "Python"], "2 of Python, CPP, Java")
    choice, = result["requirement_groups"]
    assert choice["matched"] == ["Python", "C++", "Java"]
    assert result["matching_skills"] == result["required_skills"] == ["C++", "Java", "Python"]
    assert result["total_matching"] == result["total_required"] == 2
    assert result["keyword_match_percentage"] == 100
    assert choice["gap"] is None


def test_satisfied_alternatives_are_skipped_unless_independently_requested():
    with patch("analyzer.job_matcher.calculate_semantic_job_match", return_value={}) as semantic:
        result = match_resume_to_job(["PyTorch"], "PyTorch or Machine Learning")
        assert semantic.call_args.kwargs["missing_skills"] == []
        assert result["domain_related_skills"] == []
        separate = match_resume_to_job(
            ["PyTorch"], "PyTorch or Machine Learning\nPreferred: Machine Learning"
        )
        assert semantic.call_args.kwargs["missing_skills"] == ["Machine Learning"]
        assert separate["missing_preferred_skills"] == ["Machine Learning"]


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


def test_partial_credit_uses_distinct_targets_and_evidence_in_score_order():
    rows = [
        {"required_skill": "SQL", "matched_skill": "Postgres", "similarity": 97},
        {"required_skill": "SQL", "matched_skill": "MySQL", "similarity": 93},
        {"required_skill": "SQLite", "matched_skill": "psql", "similarity": 90},
        {"required_skill": "SQLite", "matched_skill": "MySQL", "similarity": 83},
        {"required_skill": "Oracle", "matched_skill": "Git", "similarity": 70},
    ]
    jd = "Any 2 of SQL, SQLite, Oracle"
    for candidates in (rows, rows[::-1]):
        with patch("analyzer.job_matcher.calculate_semantic_job_match",
                   return_value={"semantically_related_skills": candidates}):
            result = match_resume_to_job(["psql", "MySQL", "Git"], jd)
        choice, = result["requirement_groups"]
        assert result["keyword_match_percentage"] == 90
        assert result["total_matching"] == 0
        assert choice["remaining"] == 2
        assert result["missing_required_skills"] == ["2 of SQL, SQLite, Oracle"]
        assert choice["related"] == result["semantically_related_skills"]
        assert [(item["required_skill"], item["similarity"]) for item in choice["related"]] == [
            ("SQL", 97), ("SQLite", 83),
        ]


def test_equal_similarity_prefers_option_order_then_canonical_evidence_name():
    rows = [
        {"required_skill": target, "matched_skill": source, "similarity": 80}
        for target in ("Git", "SQL") for source in ("Postgres", "MySQL")
    ]
    for candidates in (rows, rows[::-1]):
        with patch("analyzer.job_matcher.calculate_semantic_job_match",
                   return_value={"semantically_related_skills": candidates}):
            result = match_resume_to_job(["MySQL", "psql"], "SQL or Git")
        related, = result["semantically_related_skills"]
        assert (related["required_skill"], related["matched_skill"]) == ("SQL", "MySQL")


def test_only_unused_demonstrated_skills_can_fill_partial_slots():
    rows = [
        {"required_skill": "Azure", "matched_skill": "GCP", "similarity": 79},
        {"required_skill": "Azure", "matched_skill": "Amazon Web Services", "similarity": 95},
        {"required_skill": "SQL", "matched_skill": "Postgres", "similarity": 99},
    ]
    with patch("analyzer.job_matcher.calculate_semantic_job_match",
               return_value={"semantically_related_skills": rows}):
        result = match_resume_to_job(["AWS", "Google Cloud Platform"], "2 of AWS, Azure, SQL")
    assert result["semantically_related_skills"] == [rows[0]]
    assert result["keyword_match_percentage"] == 90
    assert result["missing_skills"] == ["Azure or SQL"]


def test_partial_credit_and_single_skill_accounting_preserve_the_blend():
    rows = [
        {"required_skill": "Azure", "matched_skill": "AWS", "similarity": 80},
        {"required_skill": "Docker", "matched_skill": "Kubernetes", "similarity": 75},
    ]
    with patch("analyzer.job_matcher.calculate_semantic_job_match", return_value={
        "semantically_related_skills": rows, "semantic_similarity": 54, "status": "available",
    }):
        result = match_resume_to_job(
            ["AWS", "K8s"], "Required: Azure or GCP\nPreferred: Docker",
            resume_text="Built with AWS and K8s.",
        )
    # The preferred single skill counts as related. The required choice stays open.
    assert result["keyword_match_percentage"] == round((2 * 80 + 75) / 3)
    assert result["semantic_match_percentage"] == 54
    assert result["match_percentage"] == 66
    assert result["semantic_matching_count"] == result["total_matching"] == 1
    assert result["exact_matching_count"] == 0
    assert result["missing_skills"] == ["Azure or GCP"]


def test_failed_model_preserves_the_direct_choice_and_gap():
    with patch("analyzer.job_matcher.calculate_semantic_job_match", side_effect=RuntimeError):
        result = match_resume_to_job(["SQL"], "2 of SQL, Python, Java", resume_text="Skills SQL")
    assert result["semantic_status"] == "error"
    assert result["semantic_match_percentage"] is None
    assert result["match_percentage"] == result["keyword_match_percentage"] == 50
    assert result["missing_skills"] == ["Python or Java"]


def test_offline_model_keeps_multiple_eligible_candidates_per_option(monkeypatch):
    monkeypatch.setattr("analyzer.semantic_matcher._MODEL", TFIDFModel())
    result = match_resume_to_job(["Postgres", "MySQL"], "Two of SQL, SQLite, Oracle")
    related = result["semantically_related_skills"]
    assert len({item["matched_skill"] for item in related}) == 2
    assert len({item["required_skill"] for item in related}) == 2
    assert 85 <= result["keyword_match_percentage"] <= 100
    assert result["total_matching"] == 0
    assert result["missing_skills"] == ["2 of SQL, SQLite, Oracle"]


def test_group_credit_rounds_only_after_combining_candidate_scores(monkeypatch):
    monkeypatch.setattr("analyzer.semantic_matcher._MODEL", TFIDFModel())
    # Two qualifying pairs in a three-target by two-candidate comparison.
    scores = [0.806, 0, 0, 0.816, 0, 0]
    with patch.object(TFIDFModel, "compute_similarity", side_effect=scores) as similarity:
        result = match_resume_to_job(["Java", "Python"], "Two of CSS, Git, AWS")
    assert similarity.call_count == len(scores)
    assert result["keyword_match_percentage"] == 81  # mean of 80.6 and 81.6
    assert [item["similarity"] for item in result["semantically_related_skills"]] == [82, 81]


@pytest.mark.parametrize("invalid", [-5, 130, float("nan")])
def test_invalid_similarity_cannot_distort_choice_credit(invalid):
    rows = [{"required_skill": "SQL", "matched_skill": "MySQL", "similarity": invalid}]
    with patch("analyzer.job_matcher.calculate_semantic_job_match",
               return_value={"semantically_related_skills": rows}):
        result = match_resume_to_job(["MySQL"], "SQL or Git")
    assert result["semantically_related_skills"] == []
    assert result["keyword_match_percentage"] == result["match_percentage"] == 0


@pytest.mark.parametrize("invalid", [-5, 105, float("nan")])
def test_invalid_text_similarity_falls_back_to_keyword_score(invalid):
    with patch("analyzer.job_matcher.calculate_semantic_job_match", return_value={
        "status": "available", "semantic_similarity": invalid,
    }):
        result = match_resume_to_job(["Git"], "Git or SQL", resume_text="Git")
    assert result["semantic_status"] == "error"
    assert result["semantic_match_percentage"] is None
    assert result["keyword_match_percentage"] == result["match_percentage"] == 100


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


def sample_text(skills):
    return f"Sample Applicant\nSkills\n{skills}\nProjects\nBuilt reports for a team."


def sample_pdf(skills):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, sample_text(skills))
    return io.BytesIO(bytes(pdf.output())), "example.pdf"


def sample_docx(skills):
    document = Document()
    for line in sample_text(skills).splitlines():
        document.add_paragraph(line)
    stream = io.BytesIO()
    document.save(stream)
    stream.seek(0)
    return stream, "example.docx"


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


@pytest.mark.parametrize("jd, evidence, unused", [
    ("Google Cloud Platform or Azure", "Azure", "Google Cloud"),
    ("Python or Java. Benefits: Docker or AWS", "Python", "Docker"),
    ("Required: Git. List up to 2 of Python, Java, SQL.", "Git", "Java"),
    ("List at most two of Python, Java, SQL", "Git", "Java"),
    ("Required: Git. Benefits: AWS or Docker", "Git", "Docker"),
])
def test_literal_words_outside_open_requirements_do_not_become_advice(
        client, jd, evidence, unused):
    data = client.post("/api/v1/analyze", json={
        "resume_text": "Skills\n" + evidence, "job_description": jd,
    }).get_json()["data"]
    assert data["job_match"]["missing_skills"] == []
    assert unused in [item["keyword"] for item in data["keywords"]["job_match"]["missing"]]
    assert all(unused not in tip for tip in data["keywords"]["tips"])


def test_keyword_card_only_flags_actual_skill_gaps(client):
    response = client.post("/analyze", data={
        "resume": sample_pdf("Git"),
        "job_description": "Required: Git and SQL. List at most two of Python, Java, Docker.",
    })
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "✗ SQL" in html
    assert "✗ Java" not in html
    tips = html.split(">What to do</h3>", 1)[1].split("</section>", 1)[0]
    assert "SQL" in tips and "Java" not in tips


@pytest.mark.parametrize("make_resume", [sample_pdf, sample_docx])
@pytest.mark.parametrize("skills, requirement, gap, matched, remaining, hours", [
    pytest.param("SQL", "Python or Java", "Python or Java", [], 1, 12, id="A4"),
    pytest.param("Python", "At least two of Python, Java, SQL",
                 "Java or SQL", ["Python"], 1, 8, id="A9"),
    pytest.param("Python", "Any 2 of Git, Docker, AWS",
                 "2 of Git, Docker, AWS", [], 2, 20, id="A10"),
])
def test_uploaded_resume_has_one_remaining_choice(
        client, make_resume, skills, requirement, gap, matched, remaining, hours):
    response = client.post("/api/analyze", data={
        "resume": make_resume(skills), "job_description": "Required: " + requirement,
    })
    assert response.status_code == 200
    data = response.get_json()
    choice, = data["job_match"]["requirement_groups"]
    assert choice["remaining"] == remaining
    assert choice["matched"] == matched
    assert data["job_match"]["missing_skills"] == [gap]
    advice = data["keyword_analysis"]["tips"]
    assert sum(gap in tip for tip in advice) == 1
    assert not any(name in tip for name in matched for tip in advice)
    plan = data["report"]["learning_plan"]
    assert [item["skill"] for item in plan["prioritized_skills"]] == [gap]
    item, = plan["prioritized_skills"]
    assert item["remaining"] == remaining
    assert item["options"] == [s for s in choice["options"] if s not in matched]
    assert item["estimated_hours"] == hours
    task, = [t for t in data["roadmap"]["all_tasks"] if t["category"] == "Job Alignment"]
    assert item["action"] in task["description"]
    for fmt in ("markdown", "json"):
        export = client.post("/export-learning-plan", data={
            "format": fmt, "plan_json": json.dumps(plan),
        })
        assert export.status_code == 200
        if fmt == "json":
            assert export.get_json() == plan
        else:
            markdown = export.get_data(as_text=True)
            assert item["action"] in markdown
            assert "minimum" in markdown.lower()
            assert all(name not in markdown for name in matched)


@pytest.mark.parametrize("make_resume", [None, sample_pdf, sample_docx], ids=["json", "pdf", "docx"])
@pytest.mark.parametrize("requirement, evidence, expected", [
    pytest.param("Python or Java", "Python", [], id="A1"),
    pytest.param("Python or Java", "SQL", ["Python or Java"], id="A4"),
    pytest.param("Python and Java", "Python", ["Java"], id="A5"),
    pytest.param("SQL and (Python or Java)", "Python, SQL", [], id="A6"),
    pytest.param("Two of Python, Java, SQL", "Python, SQL", [], id="A8"),
    pytest.param("Two of Python, Java, SQL", "Python", ["Java or SQL"], id="A9"),
])
def test_v1_match_and_analysis_expose_the_same_choices(
        client, make_resume, requirement, evidence, expected):
    payload = {"job_description": requirement, "resume_text": "Skills\n" + evidence}
    match = client.post("/api/v1/match", json=payload).get_json()["data"]
    if make_resume is None:
        response = client.post("/api/v1/analyze", json=payload)
    else:
        response = client.post("/api/v1/analyze", data={
            "job_description": requirement, "resume": make_resume(evidence),
        })
    assert response.status_code == 200
    analysis = response.get_json()["data"]
    assert analysis["job_match"]["keyword_match_percentage"] == match["keyword_match_percentage"]
    assert analysis["job_match"]["requirement_groups"] == match["requirement_groups"]
    assert analysis["job_match"]["missing_skills"] == match["missing_skills"] == expected
    assert "tips" in analysis["keywords"]


def test_rendered_plan_distinguishes_choice_hours_from_total_with_practice(client):
    page = client.post("/analyze", data={
        "resume": sample_pdf("Python"),
        "job_description": "Any 2 of Git, Docker, AWS",
    })
    assert page.status_code == 200
    html = page.get_data(as_text=True)
    card = html.split('id="learningPlanCard"', 1)[1].split("<form", 1)[0]
    assert "Choose 2 of Git, Docker, AWS" in card
    assert "minimum 20h" in card
    assert "minimum estimate of 32 hours, including practice" in card
    assert "Choose 2 of Git, Docker, AWS" in html.split('id="roadmap-section"', 1)[1]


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


@pytest.mark.parametrize("jd", ["Python and Java", "Seeking a punctual person to welcome visitors."])
def test_ordinary_job_match_shows_hiring_disclaimer_once(client, jd):
    response = client.post("/analyze", data={"resume": sample_pdf("Python"), "job_description": jd})
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    card = html.split("<h2>Job Description Match</h2>", 1)[1].split("</section>", 1)[0]
    assert card.count("does not represent guaranteed hiring probability") == 1


@pytest.mark.parametrize("jd, skills, phrase, keywords, gap", [
    pytest.param("Python or Java", "Python", "Python or Java — Met by Python",
                 "1 / 2 (50%)", None, id="A1"),
    pytest.param("Python or Java", "Python, Java", "Python or Java — Met by Python, Java",
                 "2 / 2 (100%)", None, id="A3"),
    pytest.param("Python or Java", "SQL", "Choose Python or Java",
                 "0 / 2 (0%)", "Python or Java", id="A4"),
    pytest.param("At least two of Python, Java, SQL", "Python",
                 "2 of Python, Java, SQL — Found Python — Choose Java or SQL",
                 "1 / 3 (33%)", "Java or SQL", id="A9"),
])
def test_html_separates_literal_presence_from_requirement_credit(
        client, jd, skills, phrase, keywords, gap):
    response = client.post("/analyze", data={"resume": sample_pdf(skills), "job_description": jd})
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert html.count("<h2>Job Description Match</h2>") == 1
    card = html.split("<h2>Job Description Match</h2>", 1)[1].split("</section>", 1)[0]
    text = " ".join(unescape(re.sub(r"<[^>]+>", "", card)).split())
    assert text.count(phrase) == 1
    if jd == "Python or Java":
        assert text.count(jd) == 1
    assert "Required" in text and "Weighted skill coverage" in text
    assert "Missing Skills (" not in text and "Matching Skills (" not in text
    assert card.count("does not represent guaranteed hiring probability") == 1
    literal = html.split("Literal keyword presence", 1)[1].split("What to do", 1)[0]
    assert keywords in " ".join(literal.split())
    assert "✗ Java" not in literal
    tips = html.split(">What to do</h3>", 1)[1].split("</section>", 1)[0]
    if gap:
        assert tips.count(gap) == 1
    else:
        assert "Java" not in tips
        assert 'id="learningPlanCard"' not in html


def test_mixed_priorities_separate_the_direct_count_and_weighted_score(client):
    response = client.post("/analyze", data={
        "resume": sample_pdf("Java, SQL"),
        "job_description": "Required: Python or Java. Preferred: Two of Git, Docker, SQL",
    })
    assert response.status_code == 200
    card = response.get_data(as_text=True).split(
        "<h2>Job Description Match</h2>", 1
    )[1].split("</section>", 1)[0]
    text = " ".join(unescape(re.sub(r"<[^>]+>", " ", card)).split())
    assert "Preferred" in text and "Found SQL" in text and "Choose Git or Docker" in text
    assert "2 of 3" in text and "Weighted skill coverage 75%" in text
    assert "2 / 3 (75%)" not in text
