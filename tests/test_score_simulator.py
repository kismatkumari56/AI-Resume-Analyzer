import copy
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document

from analyzer.resume_scorer import calculate_resume_score
from analyzer.score_simulator import InvalidEdit, simulate, snapshot
from app import app


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.text = "Alex Smith\nSkills\nPython"
        self.base = snapshot(self.text, {}, "", calculate_resume_score(self.text), {})

    def test_combined_edits_match_direct_scoring_and_undo(self):
        original = copy.deepcopy(self.base)
        edits = {"skills": "SQL", "education": "BSc", "projects": "Built a calculator"}
        result = simulate(self.base, edits)
        expected = calculate_resume_score(
            "Alex Smith\nSkills\nSQL\nEducation\nBSc\nProjects\nBuilt a calculator"
        )
        self.assertEqual(result["preview"]["breakdown"], expected["breakdown"])
        self.assertEqual(result["preview"]["score"], expected["score"])
        self.assertIsNone(result["preview"]["match"])
        self.assertEqual(result["priorities"][0]["section"], "Projects")
        del edits["projects"]
        self.assertEqual(
            simulate(self.base, edits)["preview"]["breakdown"]["Projects"], 0
        )
        self.assertEqual(simulate(self.base, {})["preview"], original["original"])
        self.assertEqual(self.base, original)

    def test_duplicate_content_cannot_cross_word_threshold(self):
        line = " ".join(["building"] * 55)
        once = simulate(self.base, {"projects": line})
        repeated = simulate(self.base, {"projects": line + "\n" + line.upper()})
        overlap = simulate(self.base, {"projects": line, "experience": line})
        self.assertEqual(repeated["preview"]["breakdown"]["Readability"], 0)
        self.assertEqual(repeated["preview"], once["preview"])
        self.assertLessEqual(overlap["preview"]["score"], once["preview"]["score"])

    def test_deletion_and_embedded_email(self):
        links = {"emails": ["alex@example.org"]}
        self.base = snapshot(
            self.text, links, "", calculate_resume_score(self.text, links), {}
        )
        result = simulate(self.base, {"skills": ""})
        self.assertEqual(result["priorities"][0]["points"], -2)
        self.assertEqual(result["preview"]["breakdown"]["Contact Information"], 5)
        self.assertEqual(result["preview"]["breakdown"]["Technical Skills"], 0)

    def test_invalid_edits(self):
        for edits in (
            None,
            [],
            {"score": 100},
            {"skills": 123},
            {"projects": "a" * 12001},
            {"skills": "Python\nEducation\nTest"},
            {"summary": "\0"},
        ):
            with self.subTest(edits=type(edits)), self.assertRaises(InvalidEdit):
                simulate(self.base, edits)


class SimulatorApiTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        config = patch.dict(
            app.config,
            TESTING=True,
            UPLOAD_FOLDER=folder.name,
            ROADMAP_DATABASE=str(Path(folder.name) / "db"),
        )
        config.start()
        self.addCleanup(config.stop)
        model = patch(
            "analyzer.job_matcher.calculate_semantic_job_match", return_value={}
        )
        model.start()
        self.addCleanup(model.stop)
        self.client = app.test_client()

    def upload(self, name="Alex", route="/api/analyze"):
        doc = Document()
        doc.add_paragraph(name + "\nSkills\nPython")
        data = io.BytesIO()
        doc.save(data)
        data.seek(0)
        response = self.client.post(
            route,
            data={
                "resume": (data, "sample.docx"),
                "job_description": "Required: Python, SQL",
            },
        )
        self.assertEqual(response.status_code, 200)
        return response

    def test_api_match_reset_and_session_isolation(self):
        first = self.upload().get_json()
        token = first["simulation"]["token"]
        second = self.upload("Sam\nEducation\nBSc").get_json()
        self.assertNotEqual(token, second["simulation"]["token"])
        with self.client.session_transaction() as sess:
            saved = dict(sess)
        data = {"token": token, "edits": {"skills": "Python, SQL"}}
        result = self.client.post("/api/simulate", json=data).get_json()
        self.assertEqual(result["original"]["score"], first["score"])
        self.assertEqual(result["preview"]["match"], 100)
        self.assertGreater(result["preview"]["match"], result["original"]["match"])
        self.assertTrue(0 <= result["preview"]["score"] <= 100)
        self.assertEqual(
            app.test_client().post("/api/simulate", json=data).status_code, 403
        )
        data["edits"] = {}
        reset = self.client.post("/api/simulate", json=data).get_json()
        self.assertEqual(reset["preview"], result["original"])
        with self.client.session_transaction() as sess:
            self.assertEqual(dict(sess), saved)
        data["token"] += "x"
        self.assertEqual(self.client.post("/api/simulate", json=data).status_code, 403)

    def test_expired_token(self):
        token = self.upload().get_json()["simulation"]["token"]
        with patch(
            "itsdangerous.timed.TimestampSigner.get_timestamp", return_value=10**10
        ):
            response = self.client.post(
                "/api/simulate", json={"token": token, "edits": {}}
            )
        self.assertEqual(response.status_code, 403)

    def test_html_and_invalid_requests(self):
        page = self.upload("</script><script>alert(1)</script>", "/analyze").get_data(
            as_text=True
        )
        self.assertIn('id="score-simulator"', page)
        self.assertNotIn("</script><script>alert(1)</script>", page)
        self.assertEqual(self.client.post("/api/simulate", json=[]).status_code, 400)
        token = self.upload().get_json()["simulation"]["token"]
        response = self.client.post(
            "/api/simulate", json={"token": token, "edits": {"score": "100"}}
        )
        self.assertEqual(response.status_code, 400)
