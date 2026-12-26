import io
import unittest

from docx import Document

from app import app
from analyzer.integrity_verifier import (
    check_technology_timeline_claims,
    validate_portfolio_links,
    verify_resume_integrity,
    verify_skill_substantiation,
)


class IntegrityVerifierTests(unittest.TestCase):
    """Unit and integration tests for skill substantiation, offline URL checks, and timeline sanity."""

    def test_empty_resume_returns_safe_defaults(self):
        result = verify_resume_integrity("")
        self.assertEqual(result["integrity_score"], 0)
        self.assertEqual(result["integrity_status"], "No Content")
        self.assertEqual(result["substantiation"]["total_claimed"], 0)
        self.assertEqual(result["links"]["total_links"], 0)
        self.assertEqual(result["timeline_anachronisms"], [])

    def test_substantiated_vs_unsubstantiated_skills(self):
        resume_text = """
        Skills
        Python, Flask, Docker, Kubernetes, GraphQL

        Work Experience
        Backend Engineer at Acme Corp (2022 - 2025)
        - Built REST APIs with Python and Flask serving 10k requests/day.

        Projects
        Containerized Task Runner
        - Packaged worker services using Docker containers.
        """
        sections = {
            "Skills": "Python, Flask, Docker, Kubernetes, GraphQL",
            "Work Experience": (
                "Backend Engineer at Acme Corp (2022 - 2025)\n"
                "- Built REST APIs with Python and Flask serving 10k requests/day."
            ),
            "Projects": "Containerized Task Runner\n- Packaged worker services using Docker containers.",
        }
        result = verify_skill_substantiation(
            resume_text,
            resume_sections=sections,
            found_skills=["Python", "Flask", "Docker", "Kubernetes", "GraphQL"],
        )

        self.assertEqual(result["total_claimed"], 5)
        self.assertEqual(result["substantiated_count"], 3)
        self.assertEqual(result["unsubstantiated_count"], 2)
        self.assertEqual(result["substantiation_rate"], 60)

        sub_map = {item["skill"]: item for item in result["substantiated_skills"]}
        self.assertIn("Python", sub_map)
        self.assertEqual(sub_map["Python"]["evidence"][0]["section"], "Work Experience")
        self.assertIn("Flask", sub_map["Python"]["evidence"][0]["snippet"])
        self.assertIn("Docker", sub_map)
        self.assertEqual(sub_map["Docker"]["evidence"][0]["section"], "Projects")

        unsub_names = [item["skill"] for item in result["unsubstantiated_skills"]]
        self.assertEqual(unsub_names, ["Kubernetes", "GraphQL"])

    def test_offline_portfolio_link_validation(self):
        text = """
        GitHub: https://github.com/octocat
        LinkedIn: https://linkedin.com/in/jane-doe-eng
        Kaggle: https://kaggle.com/janedoe
        Broken GitHub: https://github.com/
        Broken LinkedIn: https://linkedin.com/in/
        Placeholder: https://github.com/your-username
        Bad Scheme: htp://portfolio.example.com
        """
        res = validate_portfolio_links(text)
        self.assertEqual(res["total_links"], 7)
        self.assertEqual(res["valid_count"], 3)
        self.assertEqual(res["flagged_count"], 4)

        by_url = {item["url"]: item for item in res["links"]}
        self.assertEqual(by_url["https://github.com/octocat"]["status"], "valid")
        self.assertEqual(by_url["https://linkedin.com/in/jane-doe-eng"]["status"], "valid")
        self.assertEqual(by_url["https://kaggle.com/janedoe"]["status"], "valid")
        self.assertEqual(by_url["https://github.com/"]["status"], "invalid")
        self.assertEqual(by_url["https://linkedin.com/in/"]["status"], "invalid")
        self.assertEqual(by_url["https://github.com/your-username"]["status"], "warning")
        self.assertEqual(by_url["htp://portfolio.example.com"]["status"], "invalid")

    def test_timeline_anachronism_detection(self):
        text = """
        Summary
        - 12 years of FastAPI experience building microservices.
        - 10 years of Python backend development.
        - 4 years of FastAPI in production.

        Work Experience
        Senior Engineer (2012 - 2016)
        - Architected FastAPI services for internal tooling.
        """
        findings = check_technology_timeline_claims(text, reference_year=2026)

        messages = [f["message"] for f in findings]
        self.assertEqual(len(findings), 2)
        self.assertTrue(any("12 years" in f["claimed"] and f["technology"] == "FastAPI" for f in findings))
        self.assertTrue(any("2012" in f["claimed"] and f["technology"] == "FastAPI" for f in findings))
        self.assertFalse(any("Python" in msg for msg in messages))
        self.assertFalse(any("4 years" in msg for msg in messages))

    def test_combined_integrity_audit_scoring_and_status(self):
        strong_resume = """
        Contact: https://github.com/alexdev https://linkedin.com/in/alex-dev
        Skills
        Python, Flask, PostgreSQL

        Work Experience
        Software Engineer (2022 - 2025)
        - Built Python and Flask web services backed by PostgreSQL.
        """
        strong = verify_resume_integrity(
            strong_resume,
            found_skills=["Python", "Flask", "PostgreSQL"],
            reference_year=2026,
        )
        self.assertEqual(strong["integrity_score"], 100)
        self.assertEqual(strong["integrity_status"], "Verified & Well-Substantiated")

        weak_resume = """
        Contact: https://github.com/your-username
        Skills
        Python, Kubernetes, GraphQL, PyTorch

        Experience
        Intern (2011 - 2013)
        - Worked on Kubernetes clusters and 15 years of Kubernetes operations.
        """
        weak = verify_resume_integrity(
            weak_resume,
            found_skills=["Python", "Kubernetes", "GraphQL", "PyTorch"],
            reference_year=2026,
        )
        self.assertEqual(weak["integrity_status"], "Review Recommended")
        self.assertLess(weak["integrity_score"], 60)
        self.assertGreaterEqual(len(weak["timeline_anachronisms"]), 1)
        self.assertGreaterEqual(len(weak["recommendations"]), 2)

    def test_analyze_route_renders_integrity_audit_card(self):
        client = app.test_client()
        document = Document()
        for line in [
            "Jane Doe",
            "https://github.com/janedoe",
            "Skills",
            "Python, Flask, Docker",
            "Projects",
            "Resume Tool",
            "- Built Flask APIs in Python.",
        ]:
            document.add_paragraph(line)
        buffer = io.BytesIO()
        document.save(buffer)
        buffer.seek(0)

        response = client.post(
            "/analyze",
            data={
                "resume": (buffer, "resume.docx"),
                "job_description": "Python Flask developer",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("integrityAuditCard", html)
        self.assertIn("Skill Substantiation &amp; Claim Integrity", html)
        self.assertIn("Listed Only / Unsubstantiated Skills", html)


if __name__ == "__main__":
    unittest.main()
