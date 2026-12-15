from tests.extraction_helpers import mock_resume_document
import io
import json
import unittest
from unittest.mock import patch

from pypdf import PdfReader

from analyzer.anonymizer import (
    PLACEHOLDER_CANDIDATE,
    PLACEHOLDER_DEMOGRAPHIC,
    PLACEHOLDER_DOB,
    PLACEHOLDER_EMAIL,
    PLACEHOLDER_LINK,
    PLACEHOLDER_LOCATION,
    PLACEHOLDER_PHONE,
    PLACEHOLDER_PRONOUN,
    PLACEHOLDER_YEAR,
    anonymize_resume,
    build_blind_screening_pdf,
)
from analyzer.skills_extractor import extract_skills
from app import app


SAMPLE_PII_RESUME = """
Ms. Priya Sharma
123 Oak Street, Apt 4B | Bengaluru, Karnataka 560001
priya.sharma@example.com | +91 98765 43210 | linkedin.com/in/priya-sharma | github.com/priya-sharma
DOB: 14/08/1998 | Gender: Female | Nationality: Indian

SUMMARY
Priya is a backend software engineer with strong skills in Python and Flask.
She designed scalable microservices and led her team to ship features reliably.
Her other focus is mentoring new developers there.

EXPERIENCE
Senior Backend Engineer, Acme Cloud Systems
- Engineered REST APIs with Flask and PostgreSQL, reducing query latency by 35% for 5000 users.
- Built a location tracking microservice in Python and deployed containers with Docker.

PROJECTS
Smart Resume Screening Tool
- Implemented Machine Learning and NLP matching pipelines using Python and React.

EDUCATION
B.Tech in Computer Science and Engineering, National Institute of Technology
Graduated: 2020 (2016 - 2020) | CGPA: 9.1 / 10

SKILLS
Python, Flask, PostgreSQL, Docker, React, Machine Learning, NLP, REST API, SQL, Git
"""


def _extract_pdf_bytes_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


class TestResumeAnonymizer(unittest.TestCase):

    def test_empty_resume_returns_safe_result(self):
        result = anonymize_resume("")
        self.assertEqual(result["total_redactions"], 0)
        self.assertEqual(result["sanitized_text"], "")
        self.assertTrue(result["skills_intact"])

    def test_pii_and_bias_markers_are_consistently_redacted(self):
        result = anonymize_resume(SAMPLE_PII_RESUME)
        sanitized = result["sanitized_text"]

        # Sensitive PII & bias proxies must be removed
        for sensitive in (
            "Priya", "Sharma",
            "123 Oak Street", "Bengaluru", "560001",
            "priya.sharma@example.com", "98765 43210",
            "linkedin.com/in/priya-sharma", "github.com/priya-sharma",
            "14/08/1998", "Female", "Indian",
            "2016", "2020", "Ms.",
        ):
            self.assertNotIn(sensitive, sanitized, f"PII leaked: {sensitive}")

        # Expected placeholders must be present
        for placeholder in (
            PLACEHOLDER_CANDIDATE,
            PLACEHOLDER_EMAIL,
            PLACEHOLDER_PHONE,
            PLACEHOLDER_LINK,
            PLACEHOLDER_LOCATION,
            PLACEHOLDER_PRONOUN,
            PLACEHOLDER_DEMOGRAPHIC,
            PLACEHOLDER_DOB,
            PLACEHOLDER_YEAR,
        ):
            self.assertIn(placeholder, sanitized, f"Missing placeholder: {placeholder}")

        # Pronouns word-boundary accuracy: "other" and "there" must NOT become "ot[REDACTED]"
        self.assertIn("other focus", sanitized)
        self.assertIn("developers there", sanitized)

    def test_technical_credentials_projects_and_achievements_remain_intact(self):
        result = anonymize_resume(SAMPLE_PII_RESUME)
        sanitized = result["sanitized_text"]

        self.assertTrue(result["skills_intact"])
        for expected_skill in (
            "Python", "React", "Flask", "SQL", "PostgreSQL",
            "Docker", "Git", "Machine Learning", "NLP", "REST API", "Microservices",
        ):
            self.assertIn(expected_skill, result["preserved_skills"])

        # Technical phrases, projects, achievements, and non-PII words like "location tracking" stay intact
        for preserved_phrase in (
            "Senior Backend Engineer, Acme Cloud Systems",
            "REST APIs",
            "reducing query latency by 35% for 5000 users",
            "location tracking microservice",
            "Smart Resume Screening Tool",
            "Machine Learning and NLP matching pipelines",
            "Python", "Flask", "PostgreSQL", "Docker", "React",
        ):
            self.assertIn(preserved_phrase, sanitized)

    def test_blind_screening_pdf_generates_cleanly_without_pii(self):
        anonymized = anonymize_resume(SAMPLE_PII_RESUME)
        pdf_bytes = build_blind_screening_pdf({
            "score": 88,
            "skills": anonymized["preserved_skills"],
            "anonymized": anonymized,
        })

        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        pdf_text = _extract_pdf_bytes_text(pdf_bytes)
        self.assertIn("Blind-Screening Anonymized Resume", pdf_text)
        self.assertIn(PLACEHOLDER_CANDIDATE, pdf_text)
        self.assertIn("Python", pdf_text)
        self.assertNotIn("priya.sharma@example.com", pdf_text)
        self.assertNotIn("Bengaluru", pdf_text)

    def test_flask_analyze_and_download_blind_resume_routes(self):
        client = app.test_client()

        with mock_resume_document(SAMPLE_PII_RESUME):
            analyze_resp = client.post(
                "/analyze",
                data={"resume": (io.BytesIO(b"%PDF-1.4 mock"), "candidate.pdf")},
                content_type="multipart/form-data",
            )
            self.assertEqual(analyze_resp.status_code, 200)
            self.assertIn(b"Blind Screening Mode", analyze_resp.data)
            self.assertIn(b"[REDACTED CANDIDATE]", analyze_resp.data)
            self.assertIn(b"100% Technical Skills Preserved", analyze_resp.data)

        anonymized = anonymize_resume(SAMPLE_PII_RESUME)
        payload = {"score": 88, "skills": anonymized["preserved_skills"], "anonymized": anonymized}
        dl_resp = client.post(
            "/download-blind-resume",
            data={"blind_report": json.dumps(payload)},
        )
        self.assertEqual(dl_resp.status_code, 200)
        self.assertEqual(dl_resp.mimetype, "application/pdf")
        self.assertIn("blind-screening-resume.pdf", dl_resp.headers["Content-Disposition"])
        self.assertTrue(dl_resp.data.startswith(b"%PDF"))

        # Bad payload handling
        bad_resp = client.post("/download-blind-resume", data={"blind_report": "not-json"})
        self.assertEqual(bad_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
