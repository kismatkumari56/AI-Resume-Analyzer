import io
import os
import tempfile
import unittest
from unittest.mock import patch

from analyzer.api_v1 import MAX_JD_CHARS, MAX_TEXT_INPUT_CHARS, rate_limiter
from app import app


SAMPLE_RESUME_TEXT = """
Priya Sharma
priya@example.com | +91 98765 43210 | github.com/priya

SUMMARY
Backend Software Engineer building scalable REST APIs in Python and Flask.

EXPERIENCE
Software Engineer, Acme Cloud (2022 - Present)
- Built REST APIs with Flask and PostgreSQL, improving latency by 35%.
- Deployed services with Docker and Git.

PROJECTS
Analytics Engine | Python, Docker, SQL
- Processed 50000 daily events reliably.

EDUCATION
B.Tech Computer Science, NIT (2018 - 2022)

SKILLS
Python, Flask, PostgreSQL, SQL, Docker, Git, REST API
"""


class TestApiV1(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.orig_upload = app.config["UPLOAD_FOLDER"]
        cls.temp_dir = tempfile.TemporaryDirectory()
        app.config["UPLOAD_FOLDER"] = cls.temp_dir.name

    @classmethod
    def tearDownClass(cls):
        app.config["UPLOAD_FOLDER"] = cls.orig_upload
        cls.temp_dir.cleanup()

    def setUp(self):
        self.client = app.test_client()
        rate_limiter.reset()
        app.config["API_V1_RATE_LIMIT_ENABLED"] = True
        app.config["API_V1_RATE_LIMIT_MAX_REQUESTS"] = 60
        app.config["API_V1_RATE_LIMIT_WINDOW_SECONDS"] = 60

    def test_health_endpoint(self):
        resp = self.client.get("/api/v1/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["api_version"], "v1")
        self.assertEqual(body["status"], "success")
        self.assertTrue(body["data"]["healthy"])
        deps = body["data"]["dependencies"]
        self.assertTrue(deps["flask"])
        self.assertTrue(deps["pypdf"])
        self.assertTrue(deps["python_docx"])

    def test_openapi_spec_validity(self):
        resp = self.client.get("/api/v1/openapi.json")
        self.assertEqual(resp.status_code, 200)
        spec = resp.get_json()
        self.assertEqual(spec["openapi"], "3.0.3")
        self.assertIn("info", spec)
        for path in ("/api/v1/health", "/api/v1/openapi.json", "/api/v1/analyze", "/api/v1/match"):
            self.assertIn(path, spec["paths"])
        for schema in ("AnalyzeTextRequest", "MatchRequest", "SuccessEnvelope", "ErrorEnvelope"):
            self.assertIn(schema, spec["components"]["schemas"])

    def test_analyze_json_and_multipart_endpoints(self):
        # 1. JSON text input + optional JD
        resp = self.client.post(
            "/api/v1/analyze",
            json={
                "resume_text": SAMPLE_RESUME_TEXT,
                "job_description": "Seeking engineer skilled in Python, Flask, Docker, and Kubernetes.",
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["api_version"], "v1")
        self.assertEqual(body["status"], "success")
        data = body["data"]
        self.assertIn("Python", data["skills"])
        self.assertIn("score", data)
        self.assertIn("ats", data)
        self.assertTrue(data["job_match"]["has_job_description"])
        self.assertIn("Kubernetes", data["job_match"]["missing_skills"])
        self.assertIn("X-RateLimit-Limit", resp.headers)

        # 2. Multipart PDF upload with cleanup check
        with patch("analyzer.api_v1.extract_resume_text", return_value=SAMPLE_RESUME_TEXT):
            up_resp = self.client.post(
                "/api/v1/analyze",
                data={"resume": (io.BytesIO(b"%PDF-1.4 mock"), "resume.pdf")},
                content_type="multipart/form-data",
            )
            self.assertEqual(up_resp.status_code, 200)
            self.assertEqual(up_resp.get_json()["status"], "success")
            self.assertEqual(os.listdir(app.config["UPLOAD_FOLDER"]), [])

    def test_match_endpoint_skills_and_resume_text(self):
        resp = self.client.post(
            "/api/v1/match",
            json={
                "skills": ["Python", "Flask", "SQL"],
                "job_description": "Looking for Python, Flask, SQL, and Docker.",
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body["status"], "success")
        self.assertEqual(set(body["data"]["matching_skills"]), {"Python", "Flask", "SQL"})
        self.assertEqual(body["data"]["missing_skills"], ["Docker"])

    def test_standardized_error_envelopes_and_no_traceback_leakage(self):
        # 400 Bad Request: empty resume_text / missing file / invalid skills type
        bad_json = self.client.post("/api/v1/analyze", json={"resume_text": "   "})
        self.assertEqual(bad_json.status_code, 400)
        self.assertEqual(bad_json.get_json()["error"]["code"], 400)

        bad_match = self.client.post("/api/v1/match", json={"skills": "not-a-list", "job_description": "Python"})
        self.assertEqual(bad_match.status_code, 400)

        missing_file = self.client.post("/api/v1/analyze", data={}, content_type="multipart/form-data")
        self.assertEqual(missing_file.status_code, 400)

        # 415 Unsupported Media Type: bad file extension / plain text content-type
        bad_ext = self.client.post(
            "/api/v1/analyze",
            data={"resume": (io.BytesIO(b"hello"), "resume.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_ext.status_code, 415)
        self.assertEqual(bad_ext.get_json()["error"]["type"], "UnsupportedMediaType")

        bad_ct = self.client.post("/api/v1/match", data="raw", content_type="text/plain")
        self.assertEqual(bad_ct.status_code, 415)

        # 413 Payload Too Large: oversized text and oversized upload
        too_big_text = self.client.post("/api/v1/analyze", json={"resume_text": "a" * (MAX_TEXT_INPUT_CHARS + 1)})
        self.assertEqual(too_big_text.status_code, 413)
        self.assertEqual(too_big_text.get_json()["error"]["code"], 413)

        too_big_jd = self.client.post(
            "/api/v1/match",
            json={"skills": ["Python"], "job_description": "x" * (MAX_JD_CHARS + 1)},
        )
        self.assertEqual(too_big_jd.status_code, 413)

        orig_limit = app.config["MAX_CONTENT_LENGTH"]
        app.config["MAX_CONTENT_LENGTH"] = 20
        try:
            oversized_upload = self.client.post(
                "/api/v1/analyze",
                data={"resume": (io.BytesIO(b"x" * 100), "resume.pdf")},
                content_type="multipart/form-data",
            )
            self.assertEqual(oversized_upload.status_code, 413)
            self.assertEqual(oversized_upload.get_json()["status"], "error")
        finally:
            app.config["MAX_CONTENT_LENGTH"] = orig_limit

        # 500 Internal Server Error without leaking traceback details
        app.config["PROPAGATE_EXCEPTIONS"] = False
        with patch("analyzer.api_v1.calculate_resume_score", side_effect=RuntimeError("sensitive-db-secret")):
            err_500 = self.client.post("/api/v1/analyze", json={"resume_text": "Python developer"})
            self.assertEqual(err_500.status_code, 500)
            err_body = err_500.get_json()
            self.assertEqual(err_body["status"], "error")
            self.assertEqual(err_body["error"]["code"], 500)
            self.assertNotIn("sensitive-db-secret", str(err_body))

    def test_rate_limit_enforcement_returns_429(self):
        app.config["API_V1_RATE_LIMIT_MAX_REQUESTS"] = 2
        app.config["API_V1_RATE_LIMIT_WINDOW_SECONDS"] = 60

        payload = {"skills": ["Python"], "job_description": "Python"}
        r1 = self.client.post("/api/v1/match", json=payload)
        r2 = self.client.post("/api/v1/match", json=payload)
        r3 = self.client.post("/api/v1/match", json=payload)

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.headers.get("X-RateLimit-Remaining"), "1")
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.headers.get("X-RateLimit-Remaining"), "0")

        self.assertEqual(r3.status_code, 429)
        self.assertIn("Retry-After", r3.headers)
        err_json = r3.get_json()
        self.assertEqual(err_json["status"], "error")
        self.assertEqual(err_json["error"]["code"], 429)

        # Health & OpenAPI remain accessible even when /match is throttled
        self.assertEqual(self.client.get("/api/v1/health").status_code, 200)
        self.assertEqual(self.client.get("/api/v1/openapi.json").status_code, 200)


if __name__ == "__main__":
    unittest.main()
