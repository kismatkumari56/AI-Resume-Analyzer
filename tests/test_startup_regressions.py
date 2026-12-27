"""Regression coverage for the incomplete merges reported in issue #181."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import render_template
from fpdf import FPDF

from analyzer.integrity_verifier import verify_resume_integrity
from analyzer.job_matcher import canonical_job_skill, match_resume_to_job
from analyzer.skill_proficiency import estimate_skill_proficiency
from analyzer.skills_extractor import extract_skills
from app import app


class StartupRegressionTests(unittest.TestCase):

    def test_imports_and_routes_in_a_fresh_process(self):
        result = subprocess.run(
            [sys.executable, "-c", (
                "import analyzer.skills_extractor; "
                "import analyzer.job_matcher; "
                "from app import app; "
                "client = app.test_client(); "
                "assert client.get('/').status_code == 200; "
                "assert client.get('/api/v1/health').status_code == 200"
            )],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_custom_dictionary_and_hierarchy_options_work_together(self):
        dictionary = {"Custom": {"PyTorch": ["torch"], "InternalTool": []}}
        text = "Projects built with torch and InternalTool."
        self.assertEqual(
            extract_skills(text, dictionary), ["PyTorch", "InternalTool"]
        )
        expanded = extract_skills(
            text, custom_dictionary=dictionary, expand_hierarchy=True
        )
        self.assertIn("InternalTool", expanded)
        self.assertIn("Deep Learning", expanded)
        self.assertEqual(len(expanded), len(set(expanded)))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "skills.json"
            path.write_text(json.dumps(dictionary), encoding="utf-8")
            self.assertEqual(
                extract_skills(text, dictionary_path=str(path)),
                ["PyTorch", "InternalTool"],
            )

    def test_legacy_positional_hierarchy_option(self):
        self.assertEqual(extract_skills("PyTorch", False), ["PyTorch"])
        self.assertEqual(
            extract_skills("PyTorch", True),
            extract_skills("PyTorch", expand_hierarchy=True),
        )

    def test_job_skill_normalization_preserves_unknown_skills(self):
        self.assertEqual(canonical_job_skill(" psql "), "PostgreSQL")
        self.assertEqual(canonical_job_skill(" InternalTool "), "InternalTool")

    @patch("analyzer.job_matcher.calculate_semantic_job_match")
    def test_no_recognizable_requirements_returns_without_semantic_matching(self, semantic):
        result = match_resume_to_job(["Python"], "Please attach your resume.")
        self.assertTrue(result["has_job_description"])
        self.assertEqual(result["match_percentage"], 0)
        for key in ("matching_skills", "missing_skills", "required_skills",
                    "domain_related_skills", "matching_required_skills",
                    "matching_preferred_skills"):
            self.assertEqual(result[key], [])
        semantic.assert_not_called()

    @patch("analyzer.job_matcher.calculate_semantic_job_match")
    def test_weighting_keeps_taxonomy_aliases_and_semantic_partial_credit(self, semantic):
        semantic.return_value = {
            "semantically_related_skills": [{
                "required_skill": "Machine Learning",
                "matched_skill": "Deep Learning",
                "similarity": 80,
            }],
            "status": "unavailable",
        }
        result = match_resume_to_job(
            ["psql", "Deep Learning"],
            "Required: PostgreSQL, Machine Learning\nPreferred: Docker",
        )
        self.assertEqual(result["matching_required_skills"], ["PostgreSQL"])
        self.assertEqual(result["missing_skills"], ["Docker"])
        # Two required skills weigh 2 each; Docker weighs 1: (2 + .8*2)/5.
        self.assertEqual(result["keyword_match_percentage"], 72)
        self.assertEqual(result["total_matching"], 2)
        self.assertIn("Weighted skill match", result["explanation"])


class ResultTemplateRegressionTests(unittest.TestCase):

    def test_sample_pdf_renders_populated_analysis(self):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        for line in (
            "Sample Candidate | sample@example.com",
            "Skills", "Python, Flask, SQL, Git",
            "Experience", "Backend Engineer (2021 - 2023)",
            "Built Python APIs with Flask and reduced latency by 30%.",
            "Projects", "Created a SQL reporting service.",
        ):
            pdf.cell(0, 10, line, new_x="LMARGIN", new_y="NEXT")
        with tempfile.TemporaryDirectory() as directory, patch.dict(app.config, {
            "TESTING": True, "UPLOAD_FOLDER": directory,
            "ROADMAP_DATABASE": str(Path(directory) / "roadmaps.sqlite3"),
        }):
            response = app.test_client().post("/analyze", data={
                "resume": (io.BytesIO(bytes(pdf.output())), "sample.pdf"),
                "job_description": "Required: Python, Flask, SQL. Preferred: Docker.",
            }, content_type="multipart/form-data")
            self.assertEqual(response.status_code, 200)
            html = response.get_data(as_text=True)
            self.assertIn("Your Resume Analysis", html)
            self.assertIn("Job Description Match", html)
            self.assertIn("Python", html)
            for card in ("skillProficiencyCard", "integrityAuditCard", "coverLetterCard"):
                self.assertEqual(html.count(f'id="{card}"'), 1)
            self.assertEqual(list(Path(directory).glob("*.pdf")), [])

    def render_result(self, **optional):
        context = {
            "resume_score": 0, "score_breakdown": {}, "found_skills": [],
            "skill_count": 0, "suggestions": [], "recommendations": [],
            "keyword_analysis": {},
            "ats_result": {"breakdown": {}, "keywords": {}},
            "resume_text": "", "report_json": "{}",
        }
        context.update(optional)
        with app.test_request_context():
            return render_template("result.html", **context)

    def test_result_template_compiles(self):
        app.jinja_env.parse(app.jinja_loader.get_source(
            app.jinja_env, "result.html"
        )[0])

    def test_empty_results_render_without_optional_analysis(self):
        html = self.render_result()
        self.assertIn("No matching skills detected.", html)
        self.assertIn("Resume Improvement Recommendations", html)
        self.assertIn('action="/download-report"', html)

    def test_empty_optional_analysis_does_not_hide_rest_of_report(self):
        for empty in (None, {}):
            with self.subTest(empty=empty):
                html = self.render_result(
                    calibration=empty, skill_proficiency=empty,
                    integrity_audit=empty, cover_letter=empty, job_match=empty,
                )
                self.assertIn("Skills Detected", html)
                self.assertIn("ATS Compatibility Analysis", html)
                self.assertNotIn('id="skillProficiencyCard"', html)

    def test_integrity_card_renders_without_proficiency(self):
        html = self.render_result(integrity_audit=verify_resume_integrity(""))
        self.assertEqual(html.count('id="integrityAuditCard"'), 1)
        self.assertNotIn('id="skillProficiencyCard"', html)

    def test_proficiency_card_renders_with_and_without_career_history(self):
        for text in ("Skills\nPython", "Skills\nPython\n\nExperience\n"
                     "Backend Engineer (2021 - 2023)\nBuilt Python APIs."):
            with self.subTest(text=text):
                proficiency = estimate_skill_proficiency(text)
                html = self.render_result(skill_proficiency=proficiency)
                self.assertEqual(html.count('id="skillProficiencyCard"'), 1)
                self.assertIn("Skill Experience &amp; Recency Ranking", html)
                self.assertNotIn('id="integrityAuditCard"', html)

    def test_multi_role_card_renders_without_cover_letter(self):
        html = self.render_result(multi_role_match={
            "has_roles": True, "total_roles_evaluated": 1,
            "ranked_roles": [], "radar_chart": {},
        })
        self.assertEqual(html.count('id="multiRoleDashboard"'), 1)
        self.assertNotIn('id="coverLetterCard"', html)
