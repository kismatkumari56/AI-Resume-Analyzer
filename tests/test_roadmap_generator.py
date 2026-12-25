"""Unit tests for Resume Improvement Roadmap Generator (Issue #34).

Acceptance criteria tested:
- Roadmap is generated from actual analysis results.
- Tasks are organized by priority.
- Users can mark tasks as completed.
- The roadmap remains accessible during the current session.
"""

import io
import secrets
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document
from fpdf import FPDF

from analyzer.roadmap_generator import (
    calculate_roadmap_progress,
    generate_roadmap,
    get_priority_weight,
)
from app import app


class RoadmapGeneratorUnitTests(unittest.TestCase):

    def test_roadmap_generated_from_actual_weaknesses(self):
        """Acceptance Criteria 1: Roadmap is generated from actual analysis results."""
        # Resume with weak contact info, missing summary, and missing projects
        score_breakdown = {
            "Contact Information": 5,       # Missing phone
            "Professional Summary": 0,      # Missing summary
            "Technical Skills": 6,          # Only 3 skills
            "Education": 15,
            "Experience": 15,
            "Projects": 0,                  # Missing projects
            "Readability": 5,
        }
        found_skills = ["Python", "Flask", "SQL"]
        ats_result = {
            "score": 65,
            "formatting_issues": ["Missing Projects section"],
        }
        keyword_analysis = {
            "keywords": [
                {"keyword": "python", "status": "overused"},
            ]
        }

        roadmap = generate_roadmap(
            resume_score=46,
            score_breakdown=score_breakdown,
            found_skills=found_skills,
            ats_result=ats_result,
            keyword_analysis=keyword_analysis,
            target_role="Backend Developer",
        )

        all_titles = [t["title"] for t in roadmap["all_tasks"]]
        all_descs = " ".join([t["description"] for t in roadmap["all_tasks"]])

        # Generated tasks must reflect the actual deficits:
        self.assertTrue(any("Contact Information" in title for title in all_titles))
        self.assertTrue(any("Summary" in title for title in all_titles))
        self.assertTrue(any("Projects" in title for title in all_titles))
        self.assertTrue(any("Quantify" in title or "metrics" in all_descs.lower() for title in all_titles))
        self.assertTrue(any("Overused" in title or "python" in all_descs.lower() for title in all_titles))

    def test_tasks_are_organized_by_priority(self):
        """Acceptance Criteria 2: Tasks are organized by priority."""
        roadmap = generate_roadmap(
            resume_score=50,
            score_breakdown={"Contact Information": 0, "Professional Summary": 0},
            found_skills=["Python"],
        )

        self.assertIn("phases", roadmap)
        self.assertEqual(len(roadmap["phases"]), 3)

        p1 = roadmap["phases"][0]
        p2 = roadmap["phases"][1]
        p3 = roadmap["phases"][2]

        # Phase 1: High Priority (Immediate Fixes)
        self.assertEqual(p1["priority"], "High")
        self.assertIn("Immediate", p1["name"])
        for task in p1["tasks"]:
            self.assertEqual(task["priority"], "High")
            self.assertEqual(task["phase_num"], 1)

        # Phase 2: Medium Priority (Core Enhancements)
        self.assertEqual(p2["priority"], "Medium")
        self.assertIn("Core", p2["name"])
        for task in p2["tasks"]:
            self.assertEqual(task["priority"], "Medium")
            self.assertEqual(task["phase_num"], 2)

        # Phase 3: Low Priority (Strategic Growth)
        self.assertEqual(p3["priority"], "Low")
        self.assertIn("Strategic", p3["name"])
        for task in p3["tasks"]:
            self.assertEqual(task["priority"], "Low")
            self.assertEqual(task["phase_num"], 3)

        # Check weight helper
        self.assertLess(get_priority_weight("High"), get_priority_weight("Medium"))
        self.assertLess(get_priority_weight("Medium"), get_priority_weight("Low"))

    def test_users_can_mark_tasks_as_completed(self):
        """Acceptance Criteria 3: Users can mark tasks as completed and calculate progress."""
        roadmap = generate_roadmap(
            resume_score=50,
            score_breakdown={"Contact Information": 0},
            found_skills=["Python"],
        )

        total = roadmap["total_tasks"]
        self.assertGreater(total, 0)
        self.assertEqual(roadmap["completed_tasks"], 0)
        self.assertEqual(roadmap["completion_percentage"], 0)

        # Mark 2 tasks as completed
        tasks_to_complete = {roadmap["all_tasks"][0]["id"], roadmap["all_tasks"][1]["id"]}
        updated = calculate_roadmap_progress(roadmap, tasks_to_complete)

        self.assertEqual(updated["completed_tasks"], 2)
        expected_pct = round((2 / total) * 100)
        self.assertEqual(updated["completion_percentage"], expected_pct)

        # Check individual task status
        completed_task = next(t for t in updated["all_tasks"] if t["id"] == roadmap["all_tasks"][0]["id"])
        self.assertTrue(completed_task["completed"])

        # Handles None and lists gracefully without TypeError
        none_res = calculate_roadmap_progress(roadmap, None)
        self.assertEqual(none_res["completed_tasks"], 0)
        list_res = calculate_roadmap_progress(roadmap, [roadmap["all_tasks"][0]["id"]])
        self.assertEqual(list_res["completed_tasks"], 1)



class AppRoadmapSessionIntegrationTests(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = patch.dict(app.config, {
            "ROADMAP_DATABASE": Path(directory.name) / "roadmaps.sqlite3",
        })
        config.start()
        self.addCleanup(config.stop)
        model = patch(
            "analyzer.duplicate_detector.get_embedding_model",
            return_value=None,
        )
        model.start()
        self.addCleanup(model.stop)
        self.client = app.test_client()

    def test_roadmap_accessible_during_current_session(self):
        """Acceptance Criteria 4: The roadmap remains accessible during the current session."""
        # 1. Accessing /roadmap before analyzing redirects to home
        resp_before = self.client.get("/roadmap")
        self.assertEqual(resp_before.status_code, 302)

        # 2. Upload resume
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.cell(0, 10, "John Doe\njohn@example.com\nSkills: Python, Flask, SQL, Docker", new_x="LMARGIN", new_y="NEXT")

        pdf_bytes = io.BytesIO()
        pdf.output(pdf_bytes)
        pdf_bytes.seek(0)

        upload_resp = self.client.post(
            "/analyze",
            data={"resume": (pdf_bytes, "test_resume.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload_resp.status_code, 200)
        html = upload_resp.get_data(as_text=True)

        # Result page contains the roadmap section
        self.assertIn("Resume Improvement Roadmap", html)
        self.assertIn("Phase 1: Immediate Fixes", html)
        self.assertIn("Phase 2: Core Enhancements", html)
        self.assertIn("Phase 3: Strategic Growth", html)

        # 3. Accessing /roadmap directly during session works
        roadmap_resp = self.client.get("/roadmap", follow_redirects=True)
        self.assertEqual(roadmap_resp.status_code, 200)
        roadmap_html = roadmap_resp.get_data(as_text=True)
        self.assertIn("Resume Improvement Roadmap", roadmap_html)
        self.assertIn("Overall Task Completion", roadmap_html)

    def analyze_resume(self, endpoint="/api/analyze"):
        document = Document()
        document.add_paragraph("Jane Doe")
        document.add_paragraph("Skills")
        document.add_paragraph("Python, SQL")
        resume = io.BytesIO()
        document.save(resume)
        resume.seek(0)
        response = self.client.post(
            endpoint, data={"resume": (resume, "resume.docx")}
        )
        self.assertEqual(response.status_code, 200)
        return response

    def toggle(self, roadmap_id, task_id, completed=True):
        return self.client.post("/roadmap/toggle", json={
            "roadmap_id": roadmap_id,
            "task_id": task_id,
            "completed": completed,
        })

    def test_progress_isolated_across_analyses(self):
        first = self.analyze_resume("/analyze").get_data(as_text=True)
        with self.client.session_transaction() as session:
            first_id = session["roadmap_id"]
            self.assertIn("roadmap_owner", session)
            self.assertNotIn("roadmap", session)
            self.assertNotIn("completed_tasks", session)
        first_url = f"/roadmap/{first_id}"
        self.assertIn(f'href="{first_url}"', first)
        self.assertIn(f'data-roadmap-id="{first_id}"', first)
        self.assertIn('class="roadmap-save-error" role="alert"', first)
        task_id = first.split('data-task-id="', 1)[1].split('"', 1)[0]

        self.assertEqual(self.toggle(first_id, task_id).status_code, 200)
        self.assert_task_checked(first_url, task_id, expected=True)

        second = self.analyze_resume().get_json()
        second_id = second["roadmap_id"]
        second_url = f"/roadmap/{second_id}"
        self.assertNotEqual(first_id, second_id)
        self.assertEqual(self.client.get("/roadmap").location, second_url)
        self.assert_task_checked(first_url, task_id, expected=True)
        self.assert_task_checked(second_url, task_id, expected=False)

        # Both tabs have the same task checked before the older tab clears it.
        self.assertEqual(self.toggle(second_id, task_id).status_code, 200)
        self.assertEqual(
            self.toggle(first_id, task_id, completed=False).status_code, 200
        )
        self.assert_task_checked(first_url, task_id, expected=False)
        self.assert_task_checked(second_url, task_id, expected=True)
        self.assertEqual(self.client.get("/roadmap").location, second_url)

        stranger = app.test_client()
        self.assertEqual(stranger.get(first_url).status_code, 404)
        response = stranger.post("/roadmap/toggle", json={
            "roadmap_id": first_id, "task_id": task_id, "completed": True,
        })
        self.assertEqual(response.status_code, 404)

    def assert_task_checked(self, url, task_id, *, expected):
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn('class="roadmap-save-error" role="alert"', html)
        task_markup = html.split(f'data-task-id="{task_id}"', 1)[1]
        checkbox = task_markup.split(">", 1)[0]
        self.assertEqual("checked" in checkbox, expected)

    def test_large_roadmap_stays_out_of_session_cookie(self):
        roadmap = generate_roadmap(resume_score=60)
        # Random text keeps cookie compression from hiding a regression.
        roadmap["summary"] = secrets.token_urlsafe(8192)
        with patch("analyzer.analysis_pipeline.generate_roadmap", return_value=roadmap):
            response = self.analyze_resume()
        self.assertLess(len(response.headers["Set-Cookie"]), 4096)
        roadmap_id = response.get_json()["roadmap_id"]
        page = self.client.get(f"/roadmap/{roadmap_id}")
        self.assertIn(roadmap["summary"], page.get_data(as_text=True))

    def test_existing_cookie_roadmap_migrates_with_progress(self):
        task = {
            "id": "legacy-task",
            "title": "Update skill descriptions",
            "completed": False,
        }
        with self.client.session_transaction() as session:
            session["roadmap"] = {
                "total_tasks": 1,
                "all_tasks": [task],
                "phases": [{"priority": "High", "tasks": [task]}],
            }
            session["completed_tasks"] = [task["id"]]

        response = self.client.get("/roadmap")
        self.assertEqual(response.status_code, 302)
        self.assert_task_checked(
            response.location, task["id"], expected=True
        )
        with self.client.session_transaction() as session:
            self.assertEqual(set(session), {"roadmap_id", "roadmap_owner"})

    def test_database_save_failure_returns_error_and_keeps_progress(self):
        analysis = self.analyze_resume().get_json()
        roadmap_id = analysis["roadmap_id"]
        task_id = analysis["roadmap"]["all_tasks"][0]["id"]
        with patch(
            "analyzer.roadmap_store.RoadmapStore.set_completed",
            side_effect=sqlite3.OperationalError("test save failure"),
        ):
            response = self.toggle(roadmap_id, task_id)
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["code"], "ROADMAP_SAVE_FAILED")
        self.assert_task_checked(
            f"/roadmap/{roadmap_id}", task_id, expected=False
        )


if __name__ == "__main__":
    unittest.main()
