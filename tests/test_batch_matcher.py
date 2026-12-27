from tests.extraction_helpers import mock_resume_document
import io
import json
import unittest
from unittest.mock import patch

from pypdf import PdfReader

from analyzer.batch_matcher import (
    MAX_TARGET_ROLES,
    build_multi_role_pdf,
    compare_resume_to_roles,
)
from app import app


CANDIDATE_RESUME = """
Priya Sharma
priya@example.com | +91 98765 43210

SUMMARY
Backend Engineer specializing in Python, Flask, SQL, PostgreSQL, REST API, and Git.

EXPERIENCE
Software Engineer, CloudSystems (2022 - Present)
- Built Flask REST APIs backed by PostgreSQL serving 20000 users.
- Containerized staging environments with Docker.

SKILLS
Python, Flask, PostgreSQL, SQL, REST API, Docker, Git
"""

CANDIDATE_SKILLS = ["Python", "Flask", "PostgreSQL", "SQL", "REST API", "Docker", "Git"]

ROLE_BACKEND = {
    "role_name": "Backend Engineer",
    "job_description": "Seeking Backend Engineer proficient in Python, Flask, PostgreSQL, REST API, Docker, and Git.",
}
ROLE_FULLSTACK = {
    "role_name": "Full Stack Developer",
    "job_description": "Looking for Full Stack Developer skilled in Python, Flask, React, TypeScript, Docker, and SQL.",
}
ROLE_DEVOPS = {
    "role_name": "DevOps Engineer",
    "job_description": "Hiring DevOps Engineer experienced with Kubernetes, Terraform, AWS, CI/CD, Linux, and Docker.",
}


class TestMultiRolePortfolioMatcher(unittest.TestCase):

    def test_shared_embeddings_across_roles(self):
        from tests.test_embedding_cache import Encoder

        model = Encoder()
        with patch("analyzer.batch_matcher.get_embedding_model", return_value=model), \
                patch("analyzer.semantic_matcher.get_embedding_model", return_value=model):
            result = compare_resume_to_roles(
                ["Python"], [ROLE_BACKEND, ROLE_FULLSTACK, ROLE_DEVOPS],
                resume_text="candidate", resume_sections={"summary": "backend engineer"},
            )
        self.assertEqual(result["total_roles_evaluated"], 3)
        inputs = [t for batch in model.calls for t in batch]
        for text in ("candidate", "backend engineer", "Python"):
            self.assertEqual(inputs.count(text), 1)
        self.assertEqual(len(inputs), len(set(inputs)))

    def test_empty_target_roles_returns_clean_empty_bundle(self):
        res = compare_resume_to_roles(CANDIDATE_SKILLS, [])
        self.assertFalse(res["has_roles"])
        self.assertEqual(res["total_roles_evaluated"], 0)
        self.assertEqual(res["ranked_roles"], [])

        res_blank = compare_resume_to_roles(
            CANDIDATE_SKILLS,
            [{"role_name": "Blank", "job_description": "   \n  "}],
        )
        self.assertFalse(res_blank["has_roles"])

    def test_concurrent_ranking_and_upskilling_recommendations(self):
        result = compare_resume_to_roles(
            found_skills=CANDIDATE_SKILLS,
            target_roles=[ROLE_DEVOPS, ROLE_FULLSTACK, ROLE_BACKEND],
            resume_text=CANDIDATE_RESUME,
        )

        self.assertTrue(result["has_roles"])
        self.assertEqual(result["total_roles_evaluated"], 3)

        ranked = result["ranked_roles"]
        self.assertEqual([r["rank"] for r in ranked], [1, 2, 3])
        # Backend should rank #1, Full Stack #2, DevOps #3
        self.assertEqual(ranked[0]["role_name"], "Backend Engineer")
        self.assertEqual(ranked[2]["role_name"], "DevOps Engineer")
        self.assertGreaterEqual(ranked[0]["match_percentage"], ranked[1]["match_percentage"])
        self.assertGreaterEqual(ranked[1]["match_percentage"], ranked[2]["match_percentage"])

        # Least upskilling role should be Backend Engineer (0 missing skills)
        self.assertEqual(result["least_upskilling_role"]["role_name"], "Backend Engineer")
        self.assertEqual(result["least_upskilling_role"]["missing_count"], 0)
        self.assertIn("Minimal Effort", result["least_upskilling_role"]["upskilling_effort"])

        # Radar chart axes & score arrays match ranked roles
        self.assertEqual(len(result["radar_chart"]["axes"]), 3)
        self.assertEqual(len(result["radar_chart"]["overall_scores"]), 3)
        self.assertTrue(len(result["strategic_recommendations"]) >= 2)

    def test_comparative_skill_matrix_separates_common_and_specific_skills(self):
        # Role A & B share Docker & Python; DevOps uniquely requires Terraform; Fullstack uniquely requires React
        result = compare_resume_to_roles(
            found_skills=CANDIDATE_SKILLS,
            target_roles=[ROLE_BACKEND, ROLE_FULLSTACK, ROLE_DEVOPS],
        )

        # Common across 2+ roles
        self.assertIn("Docker", result["common_skills"])
        self.assertIn("Python", result["common_skills"])

        # Role-specific
        self.assertIn("React", result["role_specific_skills"]["Full Stack Developer"])
        self.assertIn("Terraform", result["role_specific_skills"]["DevOps Engineer"])

        matrix_by_skill = {row["skill"]: row for row in result["skill_matrix"]}
        self.assertTrue(matrix_by_skill["Docker"]["is_common"])
        self.assertTrue(matrix_by_skill["Docker"]["candidate_has"])
        self.assertEqual(matrix_by_skill["React"]["role_status"]["Full Stack Developer"], "missing")
        self.assertEqual(matrix_by_skill["React"]["role_status"]["Backend Engineer"], "not_required")

    def test_duplicate_jds_and_max_role_cap_edge_cases(self):
        duplicate_backend = {
            "role_name": "Backend Mirror",
            "job_description": "  seeking   backend engineer proficient in python, flask, postgresql, rest api, docker, and git. ",
        }
        same_title_diff_jd = {
            "role_name": "Backend Engineer",
            "job_description": "Looking for Go, Rust, SQL, and AWS Backend Engineer.",
        }
        extra_roles = [
            ROLE_BACKEND,
            duplicate_backend,
            same_title_diff_jd,
            ROLE_FULLSTACK,
            ROLE_DEVOPS,
            {"role_name": "ML Engineer", "job_description": "Requires TensorFlow, PyTorch, Python."},
            {"role_name": "Data Analyst", "job_description": "Requires SQL, Tableau, Pandas, Excel."},
        ]
        result = compare_resume_to_roles(CANDIDATE_SKILLS, extra_roles)

        # Duplicate JD should be filtered out with warning
        self.assertTrue(len(result["duplicate_warnings"]) == 1)
        self.assertIn("Backend Mirror", result["duplicate_warnings"][0])

        # Total evaluated capped at MAX_TARGET_ROLES (5)
        self.assertEqual(result["total_roles_evaluated"], MAX_TARGET_ROLES)

        # Colliding distinct role names disambiguated
        names = {r["role_name"] for r in result["ranked_roles"]}
        self.assertIn("Backend Engineer", names)
        self.assertIn("Backend Engineer (2)", names)

    def test_consolidated_pdf_report_export(self):
        result = compare_resume_to_roles(
            found_skills=CANDIDATE_SKILLS,
            target_roles=[ROLE_BACKEND, ROLE_FULLSTACK, ROLE_DEVOPS],
        )
        pdf_bytes = build_multi_role_pdf(result, resume_score=85)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))

        reader = PdfReader(io.BytesIO(pdf_bytes))
        pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        self.assertIn("Multi-Role Portfolio Match Report", pdf_text)
        self.assertIn("Backend Engineer", pdf_text)
        self.assertIn("Comparative Skill Matrix", pdf_text)

    def test_flask_multi_role_ui_and_download_route(self):
        client = app.test_client()

        home_resp = client.get("/")
        self.assertEqual(home_resp.status_code, 200)
        self.assertIn(b"Multi-Role Portfolio Matcher", home_resp.data)
        self.assertIn(b"target_role_jds[]", home_resp.data)

        with mock_resume_document(CANDIDATE_RESUME):
            resp = client.post(
                "/analyze",
                data={
                    "resume": (io.BytesIO(b"%PDF-1.4 mock"), "resume.pdf"),
                    "target_role_titles[]": ["Backend Engineer", "Full Stack Developer", "DevOps Engineer"],
                    "target_role_jds[]": [
                        ROLE_BACKEND["job_description"],
                        ROLE_FULLSTACK["job_description"],
                        ROLE_DEVOPS["job_description"],
                    ],
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn(b"Multi-Role Portfolio Matcher", resp.data)
            self.assertIn(b"multiRoleRadarChart", resp.data)
            self.assertIn(b"Comparative Skill Matrix", resp.data)
            self.assertIn(b"Strategic Role Recommendations", resp.data)

        multi_res = compare_resume_to_roles(
            CANDIDATE_SKILLS,
            [ROLE_BACKEND, ROLE_FULLSTACK, ROLE_DEVOPS],
        )
        dl_resp = client.post(
            "/download-multi-role-report",
            data={"multi_role_report": json.dumps({"score": 85, "multi_role_match": multi_res})},
        )
        self.assertEqual(dl_resp.status_code, 200)
        self.assertEqual(dl_resp.mimetype, "application/pdf")
        self.assertIn("multi-role-comparison-report.pdf", dl_resp.headers["Content-Disposition"])
        self.assertTrue(dl_resp.data.startswith(b"%PDF"))

        bad_resp = client.post("/download-multi-role-report", data={"multi_role_report": "invalid"})
        self.assertEqual(bad_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()

