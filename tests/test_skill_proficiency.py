from datetime import date
import io
import unittest

from docx import Document

from app import app
from analyzer.skill_proficiency import estimate_skill_proficiency, merge_month_intervals


class SkillProficiencyTests(unittest.TestCase):
    """Unit and route integration tests for Temporal Skill Proficiency Estimator (Issue #164)."""

    def test_empty_resume_returns_safe_defaults(self):
        result = estimate_skill_proficiency("")
        self.assertEqual(result["skills"], [])
        self.assertEqual(result["career_trajectory"], [])
        self.assertEqual(result["stats"]["total_skills"], 0)

    def test_overlapping_date_intervals_do_not_double_count(self):
        merged = merge_month_intervals([(2021 * 12, 2023 * 12), (2022 * 12, 2024 * 12)])
        total_months = sum(end - start for start, end in merged)
        self.assertEqual(total_months, 36)  # 2021 -> 2024 (3 years), NOT 48 months

        resume_text = """
        Skills
        Python, React

        Experience
        Backend Developer | Acme Corp (2021 - 2023)
        - Built Python services.

        Full Stack Engineer | Beta Corp (2022 - 2024)
        - Maintained Python APIs and React UI.
        """
        result = estimate_skill_proficiency(
            resume_text,
            found_skills=["Python", "React"],
            reference_date=date(2026, 6, 1),
        )
        by_skill = {item["skill"]: item for item in result["skills"]}

        self.assertEqual(by_skill["Python"]["cumulative_months"], 36)
        self.assertEqual(by_skill["Python"]["cumulative_years"], 3.0)
        self.assertEqual(by_skill["React"]["cumulative_months"], 24)
        self.assertEqual(by_skill["React"]["cumulative_years"], 2.0)

    def test_recency_tiers_proficiency_and_ranking_order(self):
        resume_text = """
        Skills
        Python, Java, C++, Docker

        Experience
        Senior Software Engineer | CloudCo (Jan 2023 - Present)
        - Production backend systems using Python and Docker.

        Software Engineer | LegacyCo (Jan 2019 - Dec 2020)
        - Built enterprise monoliths in Java and Python scripts.

        Internships
        Software Engineering Intern | StartupCo (Jan 2025 - Jun 2025)
        - Automated testing scripts in Python.

        Projects
        Compiler Lab (2021)
        - Implemented parser in C++.
        """
        result = estimate_skill_proficiency(
            resume_text,
            found_skills=["Java", "C++", "Docker", "Python", "Kubernetes"],
            reference_date=date(2026, 6, 1),
        )

        # Verify current/active Core skills outrank Recent, Older, and Undated skills
        ordered_names = [item["skill"] for item in result["skills"]]
        self.assertEqual(ordered_names[0], "Python")  # Current + Core + longest duration
        self.assertEqual(ordered_names[1], "Docker")  # Current + Core
        self.assertLess(ordered_names.index("Docker"), ordered_names.index("C++"))
        self.assertLess(ordered_names.index("C++"), ordered_names.index("Kubernetes"))

        by_skill = {item["skill"]: item for item in result["skills"]}
        self.assertEqual(by_skill["Python"]["recency_tier"], "Current / Active")
        self.assertEqual(by_skill["Python"]["proficiency_level"], "Core / Production")
        self.assertEqual(by_skill["Docker"]["recency_tier"], "Current / Active")
        self.assertEqual(by_skill["Java"]["recency_tier"], "Older (3+ yrs)")
        self.assertEqual(by_skill["Java"]["proficiency_level"], "Core / Production")
        self.assertEqual(by_skill["C++"]["proficiency_level"], "Project / Applied")
        self.assertEqual(by_skill["Kubernetes"]["recency_tier"], "Undated")
        self.assertEqual(by_skill["Kubernetes"]["proficiency_level"], "Listed Only")

    def test_career_trajectory_ordering_and_transitions(self):
        resume_text = """
        Experience
        Senior Software Engineer | FinTech Corp (2023 - Present)
        - Leading backend Python platform.

        Software Engineer | FinTech Corp (2021 - 2023)
        - Developed Flask services.

        Internships
        Backend Intern | FinTech Corp (2020 - 2021)
        - Wrote unit tests in Python.
        """
        result = estimate_skill_proficiency(
            resume_text,
            found_skills=["Python", "Flask"],
            reference_date=date(2026, 6, 1),
        )
        trajectory = result["career_trajectory"]
        self.assertEqual(len(trajectory), 3)
        self.assertEqual(trajectory[0]["start_year"], 2020)
        self.assertEqual(trajectory[1]["start_year"], 2021)
        self.assertEqual(trajectory[2]["start_year"], 2023)
        self.assertEqual(trajectory[2]["seniority_level"], "Senior / Lead / Staff")
        self.assertIn("Intern / Academic -> Mid-Level / Engineer -> Senior / Lead / Staff", result["trajectory_summary"])

    def test_undated_resume_graceful_fallback(self):
        resume_text = """
        Skills
        Python, Flask, SQL

        Projects
        Resume Tool
        - Built Flask web dashboard with SQL storage.
        """
        result = estimate_skill_proficiency(
            resume_text,
            found_skills=["Python", "Flask", "SQL"],
            reference_date=date(2026, 6, 1),
        )
        self.assertEqual(result["career_trajectory"], [])
        self.assertEqual(result["stats"]["undated_count"], 3)
        by_skill = {item["skill"]: item for item in result["skills"]}
        self.assertEqual(by_skill["Flask"]["recency_tier"], "Undated")
        self.assertEqual(by_skill["Flask"]["proficiency_level"], "Project / Applied")
        self.assertEqual(by_skill["Python"]["proficiency_level"], "Listed Only")

    def test_analyze_route_renders_proficiency_timeline_card(self):
        client = app.test_client()
        doc = Document()
        for line in [
            "Jane Doe",
            "Skills",
            "Python, Flask, Docker",
            "Experience",
            "Software Engineer | Acme Corp (2023 - Present)",
            "- Built Flask APIs using Python.",
        ]:
            doc.add_paragraph(line)
        buf = io.BytesIO()
        doc.save(buf)
        buf.seek(0)

        resp = client.post(
            "/analyze",
            data={"resume": (buf, "resume.docx"), "job_description": "Python Flask"},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("skillProficiencyCard", html)
        self.assertIn("Skill Recency &amp; Career Trajectory", html)
        self.assertIn("Current / Active", html)


if __name__ == "__main__":
    unittest.main()
