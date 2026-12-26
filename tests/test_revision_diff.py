import io
import unittest

from docx import Document

from app import app
from analyzer.revision_diff import compare_resume_revisions, compute_section_line_diffs


V1_RESUME = """John Doe
john@example.com

Skills
Python, SQL, Flask

Experience
Junior Developer at Alpha (2022 - 2024)
- Wrote backend scripts in Python.
"""

V2_RESUME = """John Doe
john@example.com | +1 555-234-5678 | https://github.com/johndoe

Professional Summary
Backend software engineer experienced in distributed Python services.

Skills
Python, Flask, Docker, Kubernetes

Education
B.Tech Computer Science, 2018 - 2022

Experience
Software Engineer at Alpha (2022 - 2025)
- Built containerized microservices with Flask and Docker, reducing latency by 35%.
- Deployed Kubernetes workloads across staging and production clusters.

Projects
Cloud Task Queue
- Implemented REST API workers using Python and Docker.
"""


class RevisionDiffEngineTests(unittest.TestCase):
    """Unit and route tests for Resume Revision Diff Engine (Issue #163)."""

    def test_empty_inputs_handled_safely(self):
        both_empty = compare_resume_revisions("", "")
        self.assertTrue(both_empty["both_empty"])
        self.assertTrue(both_empty["is_identical"])
        self.assertEqual(both_empty["deltas"]["resume_score"]["delta"], 0)
        self.assertEqual(both_empty["deltas"]["ats_score"]["delta"], 0)
        self.assertEqual(both_empty["deltas"]["jd_match_percentage"]["delta"], 0)
        self.assertEqual(both_empty["skills_diff"]["added"], [])
        self.assertEqual(both_empty["skills_diff"]["removed"], [])
        self.assertEqual(both_empty["section_diffs"]["changed_sections"], {})

        none_inputs = compare_resume_revisions(None, None)
        self.assertTrue(none_inputs["both_empty"])
        self.assertEqual(none_inputs["deltas"]["resume_score"]["v1"], 0)
        self.assertEqual(none_inputs["deltas"]["resume_score"]["v2"], 0)

    def test_identical_resumes_produce_zero_deltas(self):
        jd = "Looking for Python, Flask, and SQL engineer."
        res = compare_resume_revisions(V1_RESUME, V1_RESUME, job_description=jd)

        self.assertTrue(res["is_identical"])
        self.assertFalse(res["both_empty"])
        self.assertEqual(res["deltas"]["resume_score"]["delta"], 0)
        self.assertEqual(res["deltas"]["ats_score"]["delta"], 0)
        self.assertEqual(res["deltas"]["jd_match_percentage"]["delta"], 0)
        self.assertEqual(res["deltas"]["word_count"]["delta"], 0)
        for item in res["deltas"]["score_breakdown"].values():
            self.assertEqual(item["delta"], 0)
        for item in res["deltas"]["ats_breakdown"].values():
            self.assertEqual(item["delta"], 0)
        self.assertEqual(res["skills_diff"]["added"], [])
        self.assertEqual(res["skills_diff"]["removed"], [])
        self.assertEqual(res["section_diffs"]["changed_sections"], {})

    def test_score_ats_jd_and_skill_deltas_computed_accurately(self):
        v1_copy = str(V1_RESUME)
        v2_copy = str(V2_RESUME)
        jd = "Senior Backend Engineer: Python, Flask, Docker, Kubernetes, SQL"

        res = compare_resume_revisions(V1_RESUME, V2_RESUME, job_description=jd)

        # Original inputs are untouched
        self.assertEqual(V1_RESUME, v1_copy)
        self.assertEqual(V2_RESUME, v2_copy)

        # Score, ATS, and JD match all increase from v1 -> v2
        score_delta = res["deltas"]["resume_score"]
        self.assertGreater(score_delta["v2"], score_delta["v1"])
        self.assertEqual(score_delta["delta"], score_delta["v2"] - score_delta["v1"])

        ats_delta = res["deltas"]["ats_score"]
        self.assertGreater(ats_delta["v2"], ats_delta["v1"])
        self.assertEqual(ats_delta["delta"], ats_delta["v2"] - ats_delta["v1"])

        jd_delta = res["deltas"]["jd_match_percentage"]
        self.assertTrue(jd_delta["enabled"])
        self.assertEqual(jd_delta["v1"], 60)  # 3/5 (Python, Flask, SQL)
        self.assertEqual(jd_delta["v2"], 80)  # 4/5 (Python, Flask, Docker, Kubernetes)
        self.assertEqual(jd_delta["delta"], 20)

        # Category breakdowns reflect specific additions (Summary, Education, Projects added)
        bd = res["deltas"]["score_breakdown"]
        self.assertGreater(bd["Professional Summary"]["delta"], 0)
        self.assertGreater(bd["Education"]["delta"], 0)
        self.assertGreater(bd["Projects"]["delta"], 0)

        # Skills diff tracks added, retained, and accidentally dropped skills
        self.assertIn("Docker", res["skills_diff"]["added"])
        self.assertIn("Kubernetes", res["skills_diff"]["added"])
        self.assertIn("SQL", res["skills_diff"]["removed"])
        self.assertIn("Python", res["skills_diff"]["retained"])
        self.assertIn("Flask", res["skills_diff"]["retained"])

        # Regression warning flags removed skill / dropped JD skill
        self.assertIn("SQL", res["jd_skills_diff"]["dropped"])
        self.assertIn("Docker", res["jd_skills_diff"]["newly_matched"])
        self.assertTrue(any("SQL" in w for w in res["warnings"]))

    def test_negative_deltas_when_revising_downward(self):
        jd = "Required: Python, Flask, Docker, Kubernetes"
        res = compare_resume_revisions(V2_RESUME, V1_RESUME, job_description=jd)

        self.assertLess(res["deltas"]["resume_score"]["delta"], 0)
        self.assertLess(res["deltas"]["ats_score"]["delta"], 0)
        self.assertLess(res["deltas"]["jd_match_percentage"]["delta"], 0)
        self.assertIn("Docker", res["skills_diff"]["removed"])
        self.assertIn("SQL", res["skills_diff"]["added"])

    def test_section_level_line_diffs(self):
        diffs = compute_section_line_diffs(V1_RESUME, V2_RESUME)
        changed = diffs["changed_sections"]

        self.assertIn("skills", changed)
        self.assertIn("experience", changed)
        self.assertIn("projects", changed)
        self.assertTrue(
            any("Docker" in line for line in changed["skills"]["added_lines"])
        )
        self.assertTrue(
            any("SQL" in line for line in changed["skills"]["removed_lines"])
        )
        self.assertGreater(diffs["total_added_lines"], 0)
        self.assertGreater(diffs["total_removed_lines"], 0)

        # Fallback overall diff for unstructured plain text without section headings
        plain_diff = compute_section_line_diffs(
            "Built Python tool.",
            "Built Python and Docker tool.",
        )
        self.assertEqual(plain_diff["changed_sections"], {})
        self.assertTrue(plain_diff["overall_line_diff"]["has_changes"])
        self.assertEqual(plain_diff["total_added_lines"], 1)
        self.assertEqual(plain_diff["total_removed_lines"], 1)

    def test_compare_routes_html_json_and_docx_upload(self):
        client = app.test_client()

        get_resp = client.get("/compare")
        self.assertEqual(get_resp.status_code, 200)
        self.assertIn("Resume Revision Diff", get_resp.get_data(as_text=True))

        # JSON API endpoint
        json_resp = client.post(
            "/compare",
            json={
                "resume_v1": V1_RESUME,
                "resume_v2": V2_RESUME,
                "job_description": "Python Docker Flask",
            },
        )
        self.assertEqual(json_resp.status_code, 200)
        payload = json_resp.get_json()
        self.assertGreater(payload["deltas"]["resume_score"]["delta"], 0)
        self.assertIn("Docker", payload["skills_diff"]["added"])

        # Form submission rendering HTML delta view
        form_resp = client.post(
            "/compare",
            data={
                "resume_v1": V1_RESUME,
                "resume_v2": V2_RESUME,
                "job_description": "Python Docker Flask",
            },
        )
        self.assertEqual(form_resp.status_code, 200)
        html = form_resp.get_data(as_text=True)
        self.assertIn("revisionDiffResults", html)
        self.assertIn("+ Docker", html)

        # Optional DOCX file upload for v2 + rejection of bad extension
        doc = Document()
        doc.add_paragraph("Skills\nPython, Flask, Docker")
        buf = io.BytesIO()
        doc.save(buf)
        buf.seek(0)

        upload_resp = client.post(
            "/compare",
            data={
                "resume_v1": V1_RESUME,
                "file_v2": (buf, "revised.docx"),
                "job_description": "Python Docker",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(upload_resp.status_code, 200)
        self.assertIn("+ Docker", upload_resp.get_data(as_text=True))

        bad_ext_resp = client.post(
            "/compare",
            data={
                "file_v1": (io.BytesIO(b"abc"), "resume.txt"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_ext_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
