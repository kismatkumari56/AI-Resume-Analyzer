"""Unit & integration tests for Work Experience Seniority & Career Progression Analyzer (Issue #109)."""

from datetime import date

from analyzer.report_generator import build_report, build_txt_report
from analyzer.seniority_analyzer import (
    analyze_career_gaps,
    analyze_career_seniority,
    classify_title_seniority,
    detect_promotions,
    merge_date_intervals,
)
from analyzer.skill_gap_analyzer import analyze_skill_gap


def test_overlapping_date_intervals_merged_accurately():
    # Job 1: Jan 2021 - Dec 2022 (24 mos); Job 2: Jun 2022 - Jun 2023 (13 mos) -> 30 mos net
    exp = (
        "Software Engineer | Acme Corp | Jan 2021 - Dec 2022\n"
        "Backend Engineer | Beta Inc | Jun 2022 - Jun 2023\n"
    )
    res = analyze_career_seniority(exp)
    assert res["gross_months"] == 37
    assert res["net_months"] == 30
    assert res["net_formatted"] == "2 yrs 6 mos"


def test_title_seniority_classification_and_internship_separation():
    assert classify_title_seniority("Software Engineering Intern")["level"] == 1
    assert classify_title_seniority("Junior Backend Developer")["level"] == 2
    assert classify_title_seniority("Software Engineer", net_years=3.0)["level"] == 3
    assert classify_title_seniority("Senior DevOps Engineer")["level"] == 4
    assert classify_title_seniority("Staff Principal Architect")["level"] == 5
    assert classify_title_seniority("Engineering Manager")["level"] == 6

    exp = (
        "Software Engineering Intern | StartupX | May 2022 - Aug 2022\n"
        "Junior Developer | CorpY | Sep 2022 - Aug 2023\n"
    )
    res = analyze_career_seniority(exp)
    assert res["internship_months"] == 4
    assert res["full_time_months"] == 12


def test_internal_promotion_detection():
    exp = (
        "Junior Developer | Acme | Jan 2020 - Dec 2021\n"
        "Senior Software Engineer | Acme | Jan 2022 - Dec 2023\n"
    )
    res = analyze_career_seniority(exp)
    assert len(res["promotions"]) == 1
    promo = res["promotions"][0]
    assert promo["from_title"] == "Junior Developer"
    assert promo["to_title"] == "Senior Software Engineer"
    assert promo["level_gain"] == 2


def test_employment_gap_detection_exceeding_six_months():
    exp = (
        "Software Engineer | Alpha | Jan 2020 - Dec 2020\n"
        "Software Engineer | Beta | Sep 2021 - Dec 2022\n"
    )
    res = analyze_career_seniority(exp)
    assert len(res["employment_gaps"]) == 1
    assert res["employment_gaps"][0]["gap_months"] == 8
    assert "advisory" in res["employment_gaps"][0]


def test_skill_gap_seniority_alignment_and_reports():
    exp = "Software Engineering Intern | Startup | Jun 2024 - Aug 2024\n"
    gap = analyze_skill_gap(["Kubernetes", "Docker"], target_role="Senior DevOps Engineer", experience_text=exp)
    assert gap["seniority_alignment"] is not None
    assert gap["seniority_alignment"]["status"] == "Under-Qualified Tenure"
    assert gap["seniority_alignment"]["warning"] is not None

    sen = analyze_career_seniority(exp, target_role="Senior DevOps Engineer")
    txt = build_txt_report({"score": 70, "breakdown": {}, "skills": [], "seniority_analysis": sen})
    assert "CAREER SENIORITY & EXPERIENCE SUMMARY" in txt
    pdf = build_report({"score": 70, "breakdown": {}, "skills": [], "seniority_analysis": sen})
    assert isinstance(pdf, (bytes, bytearray)) and len(pdf) > 100
