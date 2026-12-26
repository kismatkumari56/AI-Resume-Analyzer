import io
import os
import unittest

from docx import Document

from analyzer.resume_comparator import compare_resumes
from app import app


def make_docx_bytes(lines):
    document = Document()
    for line in lines:
        document.add_paragraph(line)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


V1_LINES = [
    "Alex Rivera",
    "alex@example.com",
    "SKILLS",
    "Python, SQL",
    "EDUCATION",
    "B.Tech Computer Science, 2021 - 2025",
]

V2_LINES = [
    "Alex Rivera",
    "alex@example.com | +91 98765 43210 | github.com/alex",
    "SUMMARY",
    "Backend engineer focused on scalable Python APIs and cloud systems.",
    "SKILLS",
    "Python, SQL, Flask, Docker, Git",
    "EXPERIENCE",
    "Software Engineer Intern: Built REST APIs with Flask, improving latency by 35%.",
    "PROJECTS",
    "Resume Comparator: Built automated analysis pipeline with 95% test coverage.",
    "EDUCATION",
    "B.Tech Computer Science, 2021 - 2025",
]


class ResumeComparatorUnitTests(unittest.TestCase):
    def test_compare_resumes_detects_improvements_skills_and_sections(self):
        result = compare_resumes(
            "\n".join(V1_LINES),
            "\n".join(V2_LINES),
            label_before="v1.docx",
            label_after="v2.docx",
        )

        self.assertGreater(result["score_delta"], 0)
        self.assertGreater(result["ats_delta"], 0)
        self.assertEqual(result["summary"]["verdict"], "improved")

        gained_lower = {s.lower() for s in result["skills_diff"]["gained"]}
        self.assertIn("flask", gained_lower)
        self.assertIn("docker", gained_lower)
        self.assertEqual(result["skills_diff"]["removed"], [])

        section_map = {s["section"]: s for s in result["section_diffs"]}
        self.assertEqual(section_map["experience"]["status"], "added")
        self.assertEqual(section_map["projects"]["status"], "added")
        self.assertEqual(section_map["summary"]["status"], "added")

    def test_compare_resumes_handles_identical_texts(self):
        text = "\n".join(V1_LINES)
        result = compare_resumes(text, text)

        self.assertEqual(result["score_delta"], 0)
        self.assertEqual(result["ats_delta"], 0)
        self.assertEqual(result["summary"]["verdict"], "unchanged")
        self.assertEqual(result["skills_diff"]["gained"], [])
        self.assertEqual(result["skills_diff"]["removed"], [])


class CompareRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        self.files_before = set(os.listdir(app.config["UPLOAD_FOLDER"]))

    def tearDown(self):
        self.assertEqual(
            set(os.listdir(app.config["UPLOAD_FOLDER"])),
            self.files_before,
        )

    def test_get_compare_page_renders(self):
        resp = self.client.get("/compare-versions")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("Compare Resume Versions", html)

    def test_post_compare_html_renders_side_by_side_diff(self):
        resp = self.client.post(
            "/compare-versions",
            data={
                "resume_v1": (io.BytesIO(make_docx_bytes(V1_LINES)), "v1.docx"),
                "resume_v2": (io.BytesIO(make_docx_bytes(V2_LINES)), "v2.docx"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("v1.docx", html)
        self.assertIn("v2.docx", html)
        self.assertIn("Category Score Breakdown", html)
        self.assertIn("Section-by-Section Diff", html)

    def test_post_api_compare_returns_json_and_validates_missing_file(self):
        bad_resp = self.client.post(
            "/api/compare",
            data={"resume_v1": (io.BytesIO(make_docx_bytes(V1_LINES)), "v1.docx")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_resp.status_code, 400)
        self.assertEqual(bad_resp.get_json()["code"], "MISSING_FILE")

        ok_resp = self.client.post(
            "/api/compare",
            data={
                "resume_v1": (io.BytesIO(make_docx_bytes(V1_LINES)), "v1.docx"),
                "resume_v2": (io.BytesIO(make_docx_bytes(V2_LINES)), "v2.docx"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(ok_resp.status_code, 200)
        payload = ok_resp.get_json()
        self.assertEqual(payload["status"], "success")
        self.assertGreater(payload["comparison"]["score_delta"], 0)
