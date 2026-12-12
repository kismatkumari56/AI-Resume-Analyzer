"""Unit & route tests for Iterative Resume Version Diff & Benchmarking Engine (Issue #110)."""

import json

from app import app
from analyzer.report_generator import build_comparison_report, build_comparison_txt_report
from analyzer.version_comparator import (
    calculate_score_deltas,
    compare_resume_analyses,
    detect_resolved_roadmap_tasks,
    diff_skills,
    generate_bullet_diff,
)


def test_calculate_score_deltas_improved_degraded_identical():
    a = {"score": 60, "breakdown": {"Technical Skills": 12, "Projects": 10}}
    b = {"score": 78, "breakdown": {"Technical Skills": 18, "Projects": 20}}
    up = calculate_score_deltas(a, b)
    assert up["overall_delta"] == 18
    assert up["category_deltas"]["Technical Skills"]["delta"] == 6
    assert up["category_deltas"]["Projects"]["delta"] == 10

    down = calculate_score_deltas(b, a)
    assert down["overall_delta"] == -18

    same = calculate_score_deltas(a, a)
    assert same["overall_delta"] == 0


def test_diff_skills_isolates_added_and_dropped():
    res = diff_skills(["Python", "Flask", "SQL"], ["Python", "FastAPI", "Docker"])
    assert res["added_skills"] == ["Docker", "FastAPI"]
    assert res["dropped_skills"] == ["Flask", "SQL"]
    assert res["retained_skills"] == ["Python"]


def test_detect_resolved_roadmap_tasks():
    roadmap_a = {
        "phases": [
            {
                "phase_title": "Phase 1",
                "tasks": [
                    {"title": "Add a Professional Summary section", "category": "Professional Summary"},
                    {"title": "Learn Kubernetes for target role", "category": "Technical Skills"},
                ],
            }
        ]
    }
    analysis_b = {
        "breakdown": {"Professional Summary": 10, "Technical Skills": 16},
        "skills": ["Python", "Docker"],
    }
    res = detect_resolved_roadmap_tasks(roadmap_a, analysis_b)
    assert res["resolved_count"] == 1
    assert res["resolved_tasks"][0]["title"] == "Add a Professional Summary section"
    assert len(res["remaining_tasks"]) == 1


def test_generate_bullet_diff_and_reports():
    diff = generate_bullet_diff(
        "Built REST APIs\nFixed bugs",
        "Engineered FastAPI services reducing latency by 40%\nFixed bugs",
    )
    assert diff["added_count"] == 1
    assert diff["removed_count"] == 1
    assert diff["unchanged_count"] == 1

    comp = compare_resume_analyses(
        {"score": 50, "breakdown": {"Projects": 10}, "skills": ["Python"], "text": "Old line"},
        {"score": 70, "breakdown": {"Projects": 20}, "skills": ["Python", "Docker"], "text": "New line"},
    )
    txt = build_comparison_txt_report(comp)
    assert "+20 pts" in txt
    assert "Docker" in txt
    pdf = build_comparison_report(comp)
    assert isinstance(pdf, (bytes, bytearray)) and len(pdf) > 100


def test_compare_and_download_routes():
    client = app.test_client()
    get_res = client.get("/compare")
    assert get_res.status_code == 200

    post_res = client.post(
        "/compare",
        json={
            "baseline_text": "John Doe\njohn@example.com\nSkills: Python\n",
            "revised_text": (
                "John Doe\njohn@example.com | +1 555-234-5678\n"
                "Professional Summary: Experienced backend engineer.\n"
                "Skills: Python, Docker, FastAPI, PostgreSQL\n"
                "Projects: Built microservices reducing latency by 40%.\n"
            ),
        },
        headers={"Accept": "application/json"},
    )
    assert post_res.status_code == 200
    payload = post_res.get_json()
    assert payload["status"] == "success"
    comp = payload["comparison"]
    assert comp["overall_delta"] > 0
    assert "Docker" in comp["added_skills"]

    dl_txt = client.post(
        "/download-comparison-report",
        data={"comparison_json": json.dumps(comp), "format": "txt"},
    )
    assert dl_txt.status_code == 200
    assert b"RESUME OPTIMIZATION PROGRESS REPORT" in dl_txt.data

    dl_pdf = client.post(
        "/download-comparison-report",
        data={"comparison_json": json.dumps(comp), "format": "pdf"},
    )
    assert dl_pdf.status_code == 200
    assert dl_pdf.data.startswith(b"%PDF")
