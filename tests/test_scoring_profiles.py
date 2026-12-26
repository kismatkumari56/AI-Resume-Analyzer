import io
import unittest
from unittest.mock import patch

from analyzer.resume_scorer import calculate_resume_score
from analyzer.scoring_profiles import (
    DEFAULT_WEIGHTS,
    SCORING_PROFILES,
    detect_best_profile,
    get_profile_weights,
    score_with_profile,
)
from app import app


STUDENT_RESUME = """
Aarav Mehta
aarav@example.com | +91 98765 00001

CAREER OBJECTIVE
B.Tech Computer Science student (Expected 2026, CGPA 8.9) seeking an entry-level software developer role.

EDUCATION
B.Tech in Computer Science and Engineering, Apex University

PROJECTS
Smart Campus Tracker
Built a student attendance management platform using Python, Flask, SQL, HTML, CSS, Git, and JavaScript.
Reduced manual tracking effort by 40% across 300 students.

SKILLS
Python, Flask, SQL, HTML, CSS, JavaScript, React, Git, GitHub, MongoDB, C++
"""

SENIOR_RESUME = """
Elena Rostova
elena@example.com | +1 555-800-1234

PROFESSIONAL SUMMARY
Senior Staff Backend Architect with 8+ years of experience scaling high-throughput cloud systems.

WORK EXPERIENCE
Senior Software Engineer, CloudScale Inc (2019 - Present)
- Architected Python and Flask microservices handling 100k requests/sec.
- Led a team of 6 engineers and mentored 4 junior developers, reducing latency by 45%.
- Designed PostgreSQL and MySQL sharding strategies.

EDUCATION
B.S. in Computer Science, State University

SKILLS
Python, Flask, Django, SQL, MySQL, MongoDB, Git, GitHub, Java, C++, JavaScript
"""

DATA_ML_RESUME = """
Dr. Neha Kulkarni
neha@example.com | +91 98765 99999

PROFESSIONAL SUMMARY
Machine Learning Engineer focused on NLP, Deep Learning, and predictive modeling.

EXPERIENCE
Data Scientist, AI Labs (2022 - Present)
- Trained PyTorch and TensorFlow NLP models achieving 94% F1 score.

PUBLICATIONS
Transformer Calibration for Resume Ranking, IEEE 2024

PROJECTS
Deep Resume Matcher using Scikit-Learn, Pandas, NumPy, TensorFlow, and Python.

EDUCATION
M.Tech in Artificial Intelligence, IIT Delhi

SKILLS
Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, Scikit-Learn, Pandas, NumPy, NLP, SQL
"""


class TestScoringProfiles(unittest.TestCase):

    def test_all_profiles_sum_to_100_and_validate_keys(self):
        for key in SCORING_PROFILES:
            weights = get_profile_weights(key)
            self.assertEqual(sum(weights.values()), 100, f"Profile {key} must sum to 100")
            self.assertEqual(set(weights.keys()), set(DEFAULT_WEIGHTS.keys()))

        with self.assertRaises(ValueError):
            get_profile_weights("nonexistent_profile")

    def test_default_profile_preserves_exact_baseline_score(self):
        for sample in (STUDENT_RESUME, SENIOR_RESUME, DATA_ML_RESUME, "Minimal text"):
            baseline = calculate_resume_score(sample)
            calibrated = score_with_profile(sample, profile_key="default")
            self.assertEqual(calibrated["profile_key"], "default")
            self.assertEqual(calibrated["calibrated_score"], baseline["score"])
            self.assertEqual(calibrated["calibrated_breakdown"], baseline["breakdown"])
            self.assertEqual(calibrated["score_delta"], 0)

    def test_auto_detection_differentiates_student_senior_and_ml_profiles(self):
        stu_key, _ = detect_best_profile(STUDENT_RESUME)
        self.assertEqual(stu_key, "student_fresher")

        sen_key, _ = detect_best_profile(SENIOR_RESUME)
        self.assertEqual(sen_key, "senior_lead")

        ml_key, _ = detect_best_profile(DATA_ML_RESUME)
        self.assertEqual(ml_key, "data_ml_engineer")

        be_key, _ = detect_best_profile(
            "Software Developer\nSkills: Python, Flask, Django, React, Node.js, PostgreSQL, Docker, REST API, Microservices",
            job_description="Hiring Backend Engineer with Python, Flask, Docker, and REST API.",
        )
        self.assertEqual(be_key, "backend_fullstack")

    def test_no_unfair_penalties_for_student_without_experience_or_senior_without_projects(self):
        # Student has no formal Work Experience; student_fresher should outperform default baseline
        stu_cal = score_with_profile(STUDENT_RESUME, profile_key="auto")
        self.assertEqual(stu_cal["profile_key"], "student_fresher")
        self.assertEqual(stu_cal["baseline_breakdown"]["Experience"], 0)
        self.assertGreater(stu_cal["calibrated_score"], stu_cal["baseline_score"])
        self.assertGreater(stu_cal["score_delta"], 0)

        # Senior Engineer omits Projects section; senior_lead should NOT penalize 20 pts
        sen_cal = score_with_profile(SENIOR_RESUME, profile_key="auto")
        self.assertEqual(sen_cal["profile_key"], "senior_lead")
        self.assertEqual(sen_cal["baseline_breakdown"]["Projects"], 0)
        self.assertGreater(sen_cal["calibrated_score"], sen_cal["baseline_score"])
        self.assertGreater(sen_cal["score_delta"], 0)

        # Verify category delta tracking
        exp_delta = sen_cal["category_deltas"]["Experience"]
        self.assertEqual(exp_delta["baseline_max"], 15)
        self.assertEqual(exp_delta["calibrated_max"], 35)
        self.assertEqual(exp_delta["weight_shift"], 20)
        self.assertTrue(any("+20 pts" in msg for msg in sen_cal["explanations"]))

    def test_flask_ui_profile_dropdown_and_calibration_rendering(self):
        client = app.test_client()

        home_resp = client.get("/")
        self.assertEqual(home_resp.status_code, 200)
        self.assertIn(b'name="scoring_profile"', home_resp.data)
        self.assertIn(b"student_fresher", home_resp.data)
        self.assertIn(b"senior_lead", home_resp.data)

        with patch("app.extract_resume_text", return_value=SENIOR_RESUME):
            resp = client.post(
                "/analyze",
                data={
                    "resume": (io.BytesIO(b"%PDF-1.4 mock"), "senior.pdf"),
                    "scoring_profile": "senior_lead",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b"Active Profile: Senior / Staff / Lead Engineer", resp.data)
            self.assertIn(b"View Calibration Weight Shifts", resp.data)


if __name__ == "__main__":
    unittest.main()
