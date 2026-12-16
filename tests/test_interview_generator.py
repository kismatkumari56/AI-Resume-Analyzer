from tests.extraction_helpers import mock_resume_document
import io
import unittest
from unittest.mock import patch

from analyzer.interview_generator import (
    CATEGORY_LABELS,
    DIFFICULTY_LEVELS,
    generate_interview_questions,
)
from app import app


JUNIOR_RESUME = """
Aarav Patel
aarav@example.com | +91 98765 00001

EDUCATION
B.Tech in Computer Science, State University (2021 - 2025)

PROJECTS
Smart Campus Attendance Tracker | Python, Flask, SQLite
- Built a REST API backend with Flask to automate student attendance logging.
- Reduced manual teacher roll-call time by 40%.

SKILLS
Python, Flask, SQL, Git, HTML, CSS
"""

SENIOR_RESUME = """
Elena Rostova
elena@example.com | linkedin.com/in/elena

SUMMARY
Senior Staff Software Engineer with 7+ years of experience designing distributed systems.

EXPERIENCE
Senior Software Engineer, CloudScale Inc (2020 - Present)
- Architected multi-region microservices in Python and Go serving 200000 users.
- Led a team of 5 engineers and mentored interns through production incidents.

PROJECTS
Distributed Event Bus | Go, Docker, Kubernetes, PostgreSQL
- Engineered an event streaming broker cutting p99 latency by 45%.

SKILLS
Python, Go, Docker, Kubernetes, PostgreSQL, AWS, CI/CD, Microservices, Leadership
"""


class TestInterviewQuestionGenerator(unittest.TestCase):

    def test_empty_resume_handled_safely(self):
        result = generate_interview_questions("")
        self.assertEqual(result["total_questions"], 0)
        self.assertEqual(result["questions"], [])
        for cat in CATEGORY_LABELS:
            self.assertEqual(result["categories"][cat], [])
        for diff in DIFFICULTY_LEVELS:
            self.assertEqual(result["grouped_by_difficulty"][diff], [])

    def test_generates_all_three_categories_and_difficulty_groups(self):
        job_match = {
            "has_job_description": True,
            "missing_skills": ["Docker", "AWS"],
            "semantically_related_skills": [],
        }
        result = generate_interview_questions(
            resume_text=JUNIOR_RESUME,
            job_match=job_match,
        )

        self.assertGreater(result["total_questions"], 0)
        self.assertEqual(result["candidate_level"], "Junior")

        for cat in CATEGORY_LABELS:
            self.assertGreater(len(result["categories"][cat]), 0, f"Missing category: {cat}")

        grouped_total = sum(len(v) for v in result["grouped_by_difficulty"].values())
        self.assertEqual(grouped_total, result["total_questions"])

    def test_questions_are_dynamic_and_grounded_with_why_asked_and_rubric(self):
        res_junior = generate_interview_questions(
            resume_text=JUNIOR_RESUME,
            job_match={"has_job_description": True, "missing_skills": ["Docker"]},
        )
        res_senior = generate_interview_questions(
            resume_text=SENIOR_RESUME,
            job_match={"has_job_description": True, "missing_skills": ["React"]},
        )

        self.assertEqual(res_junior["candidate_level"], "Junior")
        self.assertEqual(res_senior["candidate_level"], "Senior/Lead")

        junior_texts = " ".join(q["question"] for q in res_junior["questions"])
        senior_texts = " ".join(q["question"] for q in res_senior["questions"])

        # Tailored to exact project titles & gaps
        self.assertIn("Smart Campus Attendance Tracker", junior_texts)
        self.assertIn("Docker", junior_texts)
        self.assertIn("Distributed Event Bus", senior_texts)
        self.assertIn("React", senior_texts)
        self.assertNotEqual(junior_texts, senior_texts)

        # Every question includes why_asked, rubric discussion points, and valid difficulty
        for bundle in (res_junior, res_senior):
            for q in bundle["questions"]:
                self.assertIn(q["difficulty"], DIFFICULTY_LEVELS)
                self.assertIn(q["category"], CATEGORY_LABELS)
                self.assertTrue(len(q["why_asked"].strip()) > 10)
                self.assertGreaterEqual(len(q["discussion_points"]), 3)

    def test_semantically_related_skill_gap_probe(self):
        job_match = {
            "has_job_description": True,
            "missing_skills": [],
            "semantically_related_skills": [
                {"required_skill": "Kubernetes", "matched_skill": "Docker", "similarity": 74}
            ],
        }
        result = generate_interview_questions(
            resume_text="PROJECTS\nWeb App\nBuilt containerized APIs with Docker and Python.",
            found_skills=["Python", "Docker"],
            job_match=job_match,
        )
        gap_qs = result["categories"]["skill_gap_probe"]
        self.assertTrue(
            any("Kubernetes" in q["question"] and "Docker" in q["question"] for q in gap_qs)
        )
        self.assertTrue(
            any("74%" in q["question"] and "semantically close" in q["why_asked"] for q in gap_qs)
        )

    def test_no_jd_falls_back_to_readiness_gap_probes(self):
        result = generate_interview_questions(resume_text=JUNIOR_RESUME)
        self.assertFalse(result["has_job_description"])
        gap_qs = result["categories"]["skill_gap_probe"]
        self.assertGreater(len(gap_qs), 0)
        self.assertTrue(any("Docker" in q["question"] or "CI/CD" in q["question"] for q in gap_qs))

    def test_flask_analyze_renders_interactive_accordion_ui(self):
        client = app.test_client()
        with mock_resume_document(JUNIOR_RESUME):
            response = client.post(
                "/analyze",
                data={
                    "resume": (io.BytesIO(b"%PDF-1.4 mock"), "resume.pdf"),
                    "job_description": "Looking for backend engineer skilled in Python, Flask, Docker, and AWS.",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"Tailored Interview Preparation", response.data)
            self.assertIn(b"interviewAccordion", response.data)
            self.assertIn(b"accordion-trigger", response.data)
            self.assertIn(b"Why this is asked:", response.data)
            self.assertIn(b"Sample Discussion Points / Expected Answer Rubric:", response.data)
            self.assertIn(b"Smart Campus Attendance Tracker", response.data)


if __name__ == "__main__":
    unittest.main()
