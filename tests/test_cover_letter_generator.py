import io
import json
import unittest
from unittest.mock import patch

from analyzer.cover_letter_generator import (
    export_cover_letter,
    generate_cover_letter,
)
from app import app


SAMPLE_RESUME = """
Priya Sharma
priya@example.com | +91 98765 43210

SUMMARY
Backend Engineer skilled in Python, Flask, PostgreSQL, and Docker.

EXPERIENCE
Software Engineer, Acme Systems (2022 - Present)
- Engineered REST APIs with Flask and PostgreSQL, reducing p95 latency by 35% across 5000 users.
- Automated container deployments using Docker and Git.

PROJECTS
Real-Time Analytics Pipeline | Python, PostgreSQL, Docker
- Built an ingestion service processing 10000 requests per minute with zero data loss.

SKILLS
Python, Flask, PostgreSQL, SQL, Docker, Git, REST API
"""

SAMPLE_JD = """
Senior Backend Engineer
Company: NovaTech Cloud
We are looking for a Senior Backend Engineer at NovaTech Cloud with experience in Python, Flask, PostgreSQL, Kubernetes, and Docker.
"""


class TestCoverLetterGenerator(unittest.TestCase):

    def test_empty_resume_returns_safe_empty_bundle(self):
        res = generate_cover_letter("")
        self.assertFalse(res["has_content"])
        self.assertEqual(res["talking_points"], [])
        self.assertEqual(res["draft_txt"], "")
        self.assertEqual(res["draft_md"], "")

    def test_deterministic_generation_grounded_in_evidence_and_jd(self):
        job_match = {
            "has_job_description": True,
            "match_percentage": 82,
            "matching_skills": ["Python", "Flask", "PostgreSQL", "Docker"],
            "semantically_related_skills": [],
            "missing_skills": ["Kubernetes"],
        }

        draft1 = generate_cover_letter(
            resume_text=SAMPLE_RESUME,
            job_match=job_match,
            job_description=SAMPLE_JD,
        )
        draft2 = generate_cover_letter(
            resume_text=SAMPLE_RESUME,
            job_match=job_match,
            job_description=SAMPLE_JD,
        )

        # Deterministic output
        self.assertEqual(draft1, draft2)
        self.assertTrue(draft1["has_content"])
        self.assertTrue(draft1["has_job_description"])
        self.assertEqual(draft1["candidate_name"], "Priya Sharma")
        self.assertEqual(draft1["target_role"], "Senior Backend Engineer")
        self.assertEqual(draft1["target_company"], "NovaTech Cloud")

        # Quantified achievements & top project cited without fabrication
        self.assertTrue(any("35%" in ach for ach in draft1["quantified_achievements"]))
        self.assertIn("Real-Time Analytics Pipeline", draft1["highlighted_projects"])

        txt = draft1["draft_txt"]
        md = draft1["draft_md"]
        for expected in ("Priya Sharma", "Senior Backend Engineer", "NovaTech Cloud", "Python", "Flask", "35%"):
            self.assertIn(expected, txt)
            self.assertIn(expected, md)

        # Talking points cite real evidence and address growth gap (Kubernetes)
        themes = [tp["theme"] for tp in draft1["talking_points"]]
        self.assertIn("Core Technical Alignment", themes)
        self.assertIn("Quantified Impact & Delivery", themes)
        self.assertIn("Growth & Ramp-Up Narrative", themes)

    def test_without_job_description_uses_placeholders_and_resume_skills(self):
        draft = generate_cover_letter(resume_text=SAMPLE_RESUME)
        self.assertFalse(draft["has_job_description"])
        self.assertEqual(draft["target_role"], "[Target Role]")
        self.assertEqual(draft["target_company"], "[Company Name]")
        self.assertIn("Python", draft["draft_txt"])
        self.assertTrue(len(draft["talking_points"]) >= 2)

    def test_export_cover_letter_txt_and_md(self):
        draft = generate_cover_letter(resume_text=SAMPLE_RESUME, job_description=SAMPLE_JD)

        txt_bytes, txt_mime, txt_name = export_cover_letter(draft, fmt="txt")
        self.assertTrue(txt_mime.startswith("text/plain"))
        self.assertEqual(txt_name, "cover-letter-draft.txt")
        self.assertIn("Senior Backend Engineer", txt_bytes.decode("utf-8"))

        md_bytes, md_mime, md_name = export_cover_letter(draft, fmt=".md")
        self.assertTrue(md_mime.startswith("text/markdown"))
        self.assertEqual(md_name, "cover-letter-draft.md")
        self.assertIn("# Cover Letter Draft", md_bytes.decode("utf-8"))

        with self.assertRaises(ValueError):
            export_cover_letter(draft, fmt="exe")
        with self.assertRaises(ValueError):
            export_cover_letter("invalid", fmt="txt")  # type: ignore[arg-type]

    def test_flask_analyze_and_download_cover_letter_routes(self):
        client = app.test_client()

        with patch("app.extract_resume_text", return_value=SAMPLE_RESUME):
            resp = client.post(
                "/analyze",
                data={
                    "resume": (io.BytesIO(b"%PDF-1.4 mock"), "resume.pdf"),
                    "job_description": SAMPLE_JD,
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b"Evidence-Backed Cover Letter &amp; Talking Points", resp.data)
            self.assertIn(b"Export as .TXT", resp.data)
            self.assertIn(b"Export as .MD", resp.data)

        draft = generate_cover_letter(resume_text=SAMPLE_RESUME, job_description=SAMPLE_JD)
        payload = json.dumps(draft)

        for fmt, ext, mime_prefix in [("txt", ".txt", "text/plain"), ("md", ".md", "text/markdown")]:
            dl = client.post(
                "/download-cover-letter",
                data={"cover_letter": payload, "format": fmt},
            )
            self.assertEqual(dl.status_code, 200)
            self.assertTrue(dl.mimetype.startswith(mime_prefix))
            self.assertIn(f"cover-letter-draft{ext}", dl.headers["Content-Disposition"])
            self.assertIn(b"Priya Sharma", dl.data)

        bad = client.post("/download-cover-letter", data={"cover_letter": "bad-json", "format": "txt"})
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
