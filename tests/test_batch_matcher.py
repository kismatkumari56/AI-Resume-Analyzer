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

    def test_portfolio_pdf_labels_weighted_coverage_only_for_choices(self):
        roles = [
            {
                "role_name": "Backend",
                "job_description": "Required: Python or Java. Preferred: Two of Git, Docker, SQL",
            },
            {"role_name": "Data", "job_description": "SQL and Git"},
        ]
        with patch("analyzer.semantic_matcher.get_embedding_model", return_value=None):
            result = compare_resume_to_roles(["Java", "SQL"], roles)
        reader = PdfReader(io.BytesIO(build_multi_role_pdf(result)))
        text = " ".join(page.extract_text() or "" for page in reader.pages)
        text = " ".join(text.split())
        self.assertIn("#1 Backend - 75% Overall", text)
        self.assertIn("Weighted skill coverage: 75%", text)
        self.assertIn("2 of 3 skill requirements met directly", text)
        self.assertIn("Keyword: 50%", text)

    def test_role_summary_counts_remaining_skills_instead_of_gap_labels(self):
        role = {"role_name": "Platform", "job_description": "Any 2 of Git, Docker, AWS"}
        with patch("analyzer.semantic_matcher.get_embedding_model", return_value=None):
            result = compare_resume_to_roles([], [role])
        ranked, = result["ranked_roles"]
        self.assertEqual(ranked["missing_skills"], ["2 of Git, Docker, AWS"])
        self.assertEqual(ranked["missing_count"], 2)
        summary = " ".join(result["strategic_recommendations"])
        self.assertIn("2 of Git, Docker, AWS", summary)
        self.assertNotIn("1 missing skill", summary)

    def test_matrix_uses_demonstrated_choices_and_one_remaining_gap(self):
        roles = [
            {"role_name": "Backend", "job_description": "Python or Java"},
            {"role_name": "Platform", "job_description": "Kubernetes and (Python or Java)"},
            {"role_name": "Data", "job_description": "Two of Python, Java, SQL"},
            {"role_name": "Mobile", "job_description": "Java"},
        ]
        with patch("analyzer.semantic_matcher.get_embedding_model", return_value=None):
            result = compare_resume_to_roles(["Python", "K8s"], roles)
        matrix = {item["skill"]: item for item in result["skill_matrix"]}
        self.assertTrue(matrix["Kubernetes"]["candidate_has"])
        self.assertEqual(matrix["Python"]["role_status"]["Backend"], "matched")
        self.assertEqual(matrix["Java"]["role_status"]["Backend"], "not_required")
        self.assertEqual(matrix["Java"]["role_status"]["Mobile"], "missing")
        self.assertEqual(matrix["Java"]["required_count"], 1)
        self.assertEqual(matrix["Java or SQL"]["role_status"]["Data"], "missing")
        self.assertNotIn("SQL", matrix)
        self.assertNotIn("Java", result["high_roi_skills"])
        backend = next(r for r in result["ranked_roles"] if r["role_name"] == "Backend")
        self.assertCountEqual(backend["required_skills"], ["Python", "Java"])
        self.assertEqual(backend["missing_skills"], [])

    def test_partial_ranking_preserves_zero_and_never_retries(self):
        def match(skills, jd, **kwargs):
            if jd == "bad":
                raise RuntimeError("sensitive resume text")
            return {"match_percentage": 0 if jd == "zero" else 90, "required_skills": ["SQL"]}

        with patch("analyzer.batch_matcher.match_resume_to_job", side_effect=match) as mock, \
                self.assertLogs("analyzer.batch_matcher") as logs:
            result = compare_resume_to_roles([], ["zero", "bad", "top"])
        self.assertEqual(mock.call_count, 3)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["radar_chart"]["overall_scores"], [90, 0])
        self.assertEqual([r["rank"] for r in result["ranked_roles"]], [1, 2])
        self.assertEqual(result["skill_matrix"][0]["required_count"], 2)
        self.assertEqual(result["unavailable_roles"][0]["status"], "failed")
        self.assertNotIn("sensitive resume text", json.dumps(result) + str(logs.output))

    def test_multiple_failures_and_pool_fallback(self):
        with patch("analyzer.batch_matcher.ThreadPoolExecutor", side_effect=RuntimeError), \
                patch("analyzer.batch_matcher.match_resume_to_job",
                      side_effect=[ValueError(), {"match_percentage": 12}, RuntimeError()]) as match:
            result = compare_resume_to_roles([], ["first", "second", "third"])
        self.assertEqual(match.call_count, 3)
        self.assertEqual(result["total_roles_evaluated"], 1)
        self.assertEqual(len(result["unavailable_roles"]), 2)
        self.assertEqual(result["best_fit_role"]["match_percentage"], 12)

    def test_partial_submission_does_not_repeat_roles(self):
        from concurrent.futures import ThreadPoolExecutor

        class InterruptedPool(ThreadPoolExecutor):
            submitted = False

            def submit(self, fn, *args, **kwargs):
                if self.submitted:
                    raise RuntimeError("worker unavailable")
                self.submitted = True
                return super().submit(fn, *args, **kwargs)

        with patch("analyzer.batch_matcher.ThreadPoolExecutor", InterruptedPool), \
                patch("analyzer.batch_matcher.match_resume_to_job", return_value={"match_percentage": 0}) as match:
            result = compare_resume_to_roles([], ["first", "second", "third"])
        self.assertEqual(result["status"], "success")
        self.assertCountEqual([call.args[1] for call in match.call_args_list], ["first", "second", "third"])

    def test_partial_report_lists_unavailable_roles(self):
        with patch("analyzer.batch_matcher.match_resume_to_job",
                   side_effect=[{"match_percentage": 70}, ValueError()]):
            result = compare_resume_to_roles([], [ROLE_BACKEND, ROLE_DEVOPS], max_workers=1)
        with patch("analyzer.batch_matcher.FPDF") as writer, patch("analyzer.batch_matcher._pdf_write") as write:
            writer.return_value.output.return_value = b"report"
            self.assertEqual(build_multi_role_pdf(result), b"report")
        lines = [call.args[1] for call in write.call_args_list]
        self.assertTrue(any("Excluded from rankings: DevOps Engineer" in line for line in lines))
        self.assertTrue(any("#1 Backend Engineer" in line for line in lines))

    def test_timeout_does_not_wait_for_encoder_cleanup(self):
        from threading import Event
        from time import monotonic
        from analyzer.embedding_cache import current_cache

        release = Event()

        def match(skills, jd, **kwargs):
            if jd == "slow":
                def encode(model, texts):
                    release.wait(4)
                    return [None]
                current_cache().resolve(object(), ["slow"], encode)
            return {"match_percentage": 60}

        try:
            with patch("analyzer.batch_matcher.match_resume_to_job", side_effect=match):
                start = monotonic()
                result = compare_resume_to_roles([], ["slow", "fast"], timeout_seconds=0.25)
                self.assertLess(monotonic() - start, 2)
        finally:
            release.set()
        self.assertEqual(result["unavailable_roles"][0]["status"], "timeout")
        self.assertEqual(result["total_roles_evaluated"], 1)

    def test_partial_and_failed_uploads(self):
        def upload(path):
            with mock_resume_document(CANDIDATE_RESUME):
                return app.test_client().post(path, data={
                    "resume": (io.BytesIO(b"%PDF-1.4 mock"), "resume.pdf"),
                    "target_role_titles[]": ["Backend", "DevOps"],
                    "target_role_jds[]": ["first", "second"],
                })

        with patch("analyzer.batch_matcher.match_resume_to_job",
                   side_effect=RuntimeError("private details")):
            response = upload("/api/analyze")
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json["multi_role_match"]["status"], "failed")
            self.assertNotIn(b"private details", response.data)
            self.assertEqual(upload("/analyze").status_code, 503)
        for path in ("/analyze", "/api/analyze"):
            with patch("analyzer.batch_matcher.match_resume_to_job",
                       side_effect=[{"match_percentage": 85}, ValueError()]):
                response = upload(path)
            self.assertEqual(response.status_code, 200)
            if response.is_json:
                self.assertEqual(response.json["multi_role_match"]["status"], "partial")
            else:
                self.assertIn(b"Evaluation unavailable", response.data)

    def test_shared_embeddings_across_roles(self):
        from tests.test_embedding_cache import Encoder

        model = Encoder()
        with patch("analyzer.semantic_matcher.get_embedding_model", return_value=model):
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

