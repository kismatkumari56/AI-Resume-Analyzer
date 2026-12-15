import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from docx import Document

from analyzer.docx_reader import MAX_UNPACKED_SIZE
from analyzer.ocr import OCRError
from app import app


def make_sample_docx_bytes(text="Jane Doe\njane@example.com\nSKILLS\nPython, SQL\n"):
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class TestAppPipelineIntegration(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = patch.dict(app.config, {
            "ROADMAP_DATABASE": Path(directory.name) / "roadmaps.sqlite3",
        })
        config.start()
        self.addCleanup(config.stop)
        self.client = app.test_client()

    def analyze_sample(self, route="/api/analyze", **fields):
        return self.client.post(route, data={
            "resume": (io.BytesIO(make_sample_docx_bytes()), "sample.docx"), **fields,
        })

    def test_single_pipeline_invocation_per_route(self):
        from analyzer.analysis_pipeline import analyze_resume

        for route in ("/analyze", "/api/analyze"):
            with self.subTest(route=route), patch("app.analyze_resume", wraps=analyze_resume) as pipeline:
                response = self.analyze_sample(route)
                pipeline.assert_called_once()
                self.assertEqual(response.status_code, 200)
                if route == "/analyze":
                    self.assertIn(b"Overall Resume Score", response.data)
                else:
                    payload = response.get_json()
                    self.assertEqual(payload["skills"], payload["report"]["skills"])
                    self.assertEqual(payload["score_breakdown"], payload["report"]["breakdown"])

    def test_report_payload_includes_ats_and_keywords(self):
        payload = self.analyze_sample().get_json()
        report = payload["report"]
        for key in ("ats_result", "keyword_analysis", "section_quality", "roadmap"):
            self.assertIsNotNone(report[key])
            self.assertEqual(report[key], payload[key])
        response = self.client.post("/api/download-txt-report", json={"report": report})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"ATS COMPATIBILITY", response.data)
        self.assertIn(b"RESUME IMPROVEMENT ROADMAP", response.data)

    def test_interview_failure_keeps_html_and_download(self):
        with patch("analyzer.analysis_pipeline.generate_interview_questions", side_effect=RuntimeError("private")):
            response = self.analyze_sample("/analyze")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Interview preparation is unavailable", response.data)
        self.assertIn(b"Overall Resume Score", response.data)
        self.assertIn(b'name="report"', response.data)
        self.assertNotIn(b"private", response.data)

    def test_multiple_failures_keep_other_results(self):
        with patch("analyzer.analysis_pipeline.check_timeline_consistency", side_effect=RuntimeError("private")), \
                patch("analyzer.analysis_pipeline.detect_certifications", side_effect=ValueError("private")):
            response = self.analyze_sample()
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["status"], "partial")
        self.assertEqual({w["analyzer"] for w in payload["warnings"]}, {"timeline", "certifications"})
        for name in ("timeline", "certifications"):
            self.assertIsNone(payload[name])
            self.assertEqual(payload["analyzer_status"][name], "failed")
        self.assertIsNotNone(payload["readability"])
        self.assertIn("Python", payload["skills"])
        self.assertEqual(payload["report"]["warnings"], payload["warnings"])
        self.assertNotIn(b"private", response.data)
        download = self.client.post("/api/download-txt-report", json={"report": payload["report"]})
        self.assertEqual(download.status_code, 200)
        self.assertIn(b"UNAVAILABLE SECTIONS", download.data)
        self.assertIn(b"Python", download.data)

    def test_skill_gap_dependency_skips_only_seniority(self):
        with patch("analyzer.analysis_pipeline.analyze_skill_gap", side_effect=RuntimeError()), \
                patch("analyzer.analysis_pipeline.analyze_career_seniority") as seniority:
            payload = self.analyze_sample().get_json()
        seniority.assert_not_called()
        self.assertEqual(payload["analyzer_status"]["seniority_analysis"], "skipped")
        self.assertIsNone(payload["seniority_analysis"])
        self.assertTrue(payload["roadmap"]["phases"])

    def test_semantic_failure_preserves_keyword_match(self):
        with patch("analyzer.job_matcher.calculate_semantic_job_match",
                   side_effect=RuntimeError("private")):
            response = self.analyze_sample(job_description="Python and SQL developer")
        payload = response.get_json()
        self.assertEqual(payload["analyzer_status"]["semantic_matching"], "failed")
        self.assertTrue(payload["job_match"]["matching_skills"])
        self.assertNotIn(b"private", response.data)

    def test_roadmap_storage_failure_keeps_read_only_plan(self):
        with patch("app.save_new_roadmap", side_effect=RuntimeError()):
            response = self.analyze_sample("/analyze")
        self.assertIn(b"Saving roadmap progress is unavailable", response.data)
        self.assertIn(b"3-Phase Action Plan", response.data)
        self.assertNotIn(b"Open Full View", response.data)

    def test_roadmap_incorporates_selected_target_role_and_skill_gap(self):
        """Skill gap & target role must propagate into generated improvement roadmap."""
        resp = self.client.post(
            "/api/analyze",
            data={
                "resume": (io.BytesIO(make_sample_docx_bytes()), "resume.docx"),
                "target_role": "Frontend Developer",
            },
            content_type="multipart/form-data",
            headers={"Accept": "application/json"},
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertEqual(payload["status"], "success")
        self.assertEqual(payload["skill_gap"]["target_role"], "Frontend Developer")
        self.assertEqual(payload["roadmap"]["target_role"], "Frontend Developer")

        # Verify skill-gap remediation tasks exist in roadmap
        categories = {t["category"] for t in payload["roadmap"]["all_tasks"]}
        self.assertIn("Skill Development", categories)

    def test_api_analyze_includes_all_pipeline_modules(self):
        """API JSON response should provide complete parity with UI analysis sections."""
        resp = self.client.post(
            "/api/analyze",
            data={"resume": (io.BytesIO(make_sample_docx_bytes()), "resume.docx")},
            content_type="multipart/form-data",
            headers={"Accept": "application/json"},
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertEqual(payload["warnings"], [])
        self.assertEqual(payload["analyzer_status"]["score"], "success")
        for key in (
            "section_quality",
            "project_analysis",
            "action_verbs",
            "readability",
            "timeline",
            "certifications",
            "achievements",
            "duplicate_analysis",
            "skill_gap",
            "roadmap",
        ):
            self.assertIn(key, payload)

    @patch("analyzer.analysis_pipeline.match_resume_to_job")
    def test_job_matcher_is_not_called_twice_per_request(self, mock_matcher):
        """match_resume_to_job must execute only once per /analyze invocation."""
        mock_matcher.return_value = {
            "has_job_description": False,
            "matching_skills": [],
            "missing_skills": [],
            "match_percentage": 0,
        }
        resp = self.client.post(
            "/analyze",
            data={"resume": (io.BytesIO(make_sample_docx_bytes()), "resume.docx")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        mock_matcher.assert_called_once()

    def test_api_fake_docx_returns_400_json_error(self):
        """Invalid DOCX file sent to /api/analyze must return 400 JSON, not 200 plain text."""
        resp = self.client.post(
            "/api/analyze",
            data={"resume": (io.BytesIO(b"corrupted non-docx bytes"), "fake.docx")},
            content_type="multipart/form-data",
            headers={"Accept": "application/json"},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertTrue(resp.is_json)
        data = resp.get_json()
        self.assertEqual(data["status"], "error")
        self.assertEqual(data["code"], "INVALID_DOCX_FILE")

    @patch("app.extract_resume_document", side_effect=OCRError("Tesseract OCR not available"))
    def test_api_ocr_error_returns_422_json_error(self, _mock_extract):
        """OCRError must route through format_error_response with 422 JSON for API clients."""
        resp = self.client.post(
            "/api/analyze",
            data={"resume": (io.BytesIO(b"%PDF-1.4 dummy"), "scanned.pdf")},
            content_type="multipart/form-data",
            headers={"Accept": "application/json"},
        )
        self.assertEqual(resp.status_code, 422)
        self.assertTrue(resp.is_json)
        data = resp.get_json()
        self.assertEqual(data["code"], "OCR_PROCESSING_ERROR")
        self.assertIn("Tesseract OCR", data["error"])

    def test_roadmap_toggle_rejects_missing_or_invalid_task_id(self):
        """/roadmap/toggle must reject null or nonexistent task_ids instead of polluting session."""
        # Initialize valid session roadmap
        self.client.post(
            "/analyze",
            data={"resume": (io.BytesIO(make_sample_docx_bytes()), "resume.docx")},
            content_type="multipart/form-data",
        )

        with self.client.session_transaction() as session:
            roadmap_id = session["roadmap_id"]

        resp_missing = self.client.post(
            "/roadmap/toggle",
            json={"roadmap_id": roadmap_id, "completed": True},
        )
        self.assertEqual(resp_missing.status_code, 400)
        self.assertEqual(resp_missing.get_json()["code"], "INVALID_TASK_ID")

        resp_invalid = self.client.post(
            "/roadmap/toggle",
            json={
                "roadmap_id": roadmap_id,
                "task_id": "non_existent_id",
                "completed": True,
            },
        )
        self.assertEqual(resp_invalid.status_code, 400)
        self.assertEqual(resp_invalid.get_json()["code"], "INVALID_TASK_ID")

    def test_docx_header_and_table_order_preserved_in_analyze_pipeline(self):
        """Contact info in DOCX header and skills inside a table must be extracted in order."""
        doc = Document()
        doc.sections[0].header.paragraphs[0].text = "alex@example.com | +1 555 234 5678"
        doc.add_paragraph("SKILLS")
        table = doc.add_table(rows=1, cols=2)
        table.rows[0].cells[0].merge(table.rows[0].cells[1]).text = "Python, Docker, Kubernetes"
        doc.add_paragraph("EXPERIENCE")
        doc.add_paragraph("Built cloud APIs.")
        buf = io.BytesIO()
        doc.save(buf)
        buf.seek(0)

        resp = self.client.post(
            "/api/analyze",
            data={"resume": (buf, "resume.docx")},
            content_type="multipart/form-data",
            headers={"Accept": "application/json"},
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertEqual(payload["score_breakdown"]["Contact Information"], 10)
        self.assertIn("Docker", payload["skills"])
        self.assertIn("Kubernetes", payload["resume_sections"]["skills"])

    def test_api_docx_zip_bomb_rejected_with_400(self):
        """Oversized unpacked DOCX archive must be rejected before Document parsing."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("word/document.xml", "<w:document/>")
            archive.writestr("big.bin", b"0" * (MAX_UNPACKED_SIZE + 1))
        buf.seek(0)

        resp = self.client.post(
            "/api/analyze",
            data={"resume": (buf, "bomb.docx")},
            content_type="multipart/form-data",
            headers={"Accept": "application/json"},
        )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["code"], "INVALID_DOCX_FILE")

    def test_frontend_templates_and_script_hygiene(self):
        """Verify unified upload script, valid CSS syntax, and non-hardcoded secret key."""
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root_dir, "static", "script.js"), encoding="utf-8") as f:
            script = f.read()
        with open(os.path.join(root_dir, "templates", "result.html"), encoding="utf-8") as f:
            result_html = f.read()

        self.assertNotIn("fileSizeError", script)
        self.assertNotIn("flex-wrap: gap:", result_html)
        self.assertNotEqual(app.secret_key, "resume-ai-roadmap-session-key-2026")


if __name__ == "__main__":
    unittest.main()
