"""Unit tests for Quantifiable Impact & Achievement Metrics Engine (Issue #108)."""

from analyzer.impact_analyzer import (
    analyze_quantifiable_impact,
    classify_bullet_metrics,
    extract_bullets,
)
from analyzer.report_generator import build_report, build_txt_report
from analyzer.section_quality import analyze_section_quality


def test_extract_bullets_parses_mixed_markers():
    section = (
        "- Engineered FastAPI endpoints reducing latency by 42%\n"
        "• Mentored 6 junior engineers across 3 squads\n"
        "1. Automated CI/CD pipeline with Docker and GitHub Actions\n"
    )
    bullets = extract_bullets(section)
    assert len(bullets) == 3
    assert bullets[0].startswith("Engineered")
    assert bullets[1].startswith("Mentored")


def test_classify_strong_xyz_and_categories():
    perf = classify_bullet_metrics(
        "Engineered asynchronous REST APIs in FastAPI, reducing query latency by 42% for 250k users"
    )
    assert perf["tier"] == "Strong XYZ / STAR"
    assert perf["has_metric"] is True
    assert perf["has_action_verb"] is True
    assert "performance_latency" in perf["categories"]
    assert "scale_volume" in perf["categories"]

    fin = classify_bullet_metrics("Optimized AWS spend via caching, achieving $120k cost savings")
    assert fin["tier"] == "Strong XYZ / STAR"
    assert "financial_business" in fin["categories"]

    rel = classify_bullet_metrics("Increased test coverage from 60% to 92% with 99.99% uptime")
    assert rel["tier"] == "Strong XYZ / STAR"
    assert "quality_reliability" in rel["categories"]

    lead = classify_bullet_metrics("Led cross-functional team of 12 engineers to deliver microservices")
    assert lead["tier"] == "Strong XYZ / STAR"
    assert "team_leadership" in lead["categories"]


def test_classify_partial_and_passive_bullets():
    partial = classify_bullet_metrics("Developed backend microservices using Python and PostgreSQL")
    assert partial["tier"] == "Partial / Semi-Quantified"
    assert partial["has_metric"] is False
    assert partial["rewrite_suggestion"] is not None

    passive = classify_bullet_metrics("Responsible for fixing bugs and helping with deployments")
    assert passive["tier"] == "Passive / Duty-Based"
    assert passive["has_metric"] is False
    assert "XYZ framework" in passive["rewrite_suggestion"]


def test_analyze_quantifiable_impact_density_and_aggregation():
    exp = (
        "- Engineered FastAPI services reducing p95 latency by 40% for 100k users\n"
        "- Responsible for writing SQL queries and maintaining servers\n"
    )
    proj = "- Built React dashboard with TypeScript and Redis caching, 2.5x speedup\n"
    result = analyze_quantifiable_impact(experience_text=exp, projects_text=proj)

    assert result["total_bullets"] == 3
    assert result["quantified_bullets"] == 2
    assert result["impact_density_ratio"] == 66.7
    assert result["tier_counts"]["Strong XYZ / STAR"] == 2
    assert result["tier_counts"]["Passive / Duty-Based"] == 1
    assert result["experience"]["total_bullets"] == 2
    assert result["projects"]["total_bullets"] == 1


def test_section_quality_and_report_integration():
    passive_exp = (
        "Software Engineer | Jan 2022 - Present\n"
        "- Responsible for writing backend APIs and fixing database bugs every day.\n"
        "- Worked on frontend components and helped with team meetings regularly.\n"
    )
    sq = analyze_section_quality(passive_exp, resume_sections={"experience": passive_exp})
    exp_section = sq["sections"]["experience"]
    assert exp_section["impact_density_ratio"] == 0.0
    assert any("quantifiable metrics" in g.lower() for g in exp_section["gaps"])

    impact = analyze_quantifiable_impact(experience_text=passive_exp)
    txt = build_txt_report({"score": 70, "breakdown": {}, "skills": [], "impact_analysis": impact})
    assert "QUANTIFIABLE IMPACT & ACHIEVEMENT ANALYSIS" in txt
    pdf_bytes = build_report({"score": 70, "breakdown": {}, "skills": [], "impact_analysis": impact})
    assert isinstance(pdf_bytes, (bytes, bytearray)) and len(pdf_bytes) > 100
