import io
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

from docx import Document

from app import app
from analyzer.portfolio_validator import (
    classify_link,
    probe_url_reachability,
    validate_portfolio,
)
from analyzer.suggestions import generate_recommendations


class PortfolioValidatorTests(unittest.TestCase):
    """Unit and route tests for Portfolio & GitHub Link Validator (Issue #188)."""

    def test_classify_link_categories(self):
        self.assertEqual(classify_link("https://github.com/octocat"), "GitHub")
        self.assertEqual(classify_link("https://linkedin.com/in/jane-doe"), "LinkedIn")
        self.assertEqual(classify_link("https://myproject.readthedocs.io/en/latest/"), "Docs")
        self.assertEqual(classify_link("https://kaggle.com/janedoe"), "Docs")
        self.assertEqual(classify_link("https://janedoe.dev/projects"), "Portfolio")

    def test_empty_and_missing_links(self):
        res = validate_portfolio("")
        self.assertEqual(res["completeness_score"], 0)
        self.assertEqual(res["rating"], "No Portfolio Links")
        self.assertEqual(res["total_links"], 0)

    def test_offline_syntax_and_signal_scoring(self):
        strong_text = """
        Contact
        https://github.com/alexdev
        https://github.com/alexdev/resume-ai-project
        https://linkedin.com/in/alex-developer
        https://alexdev.vercel.app
        https://alexdev.readthedocs.io
        """
        strong = validate_portfolio(strong_text, check_reachability=False)
        self.assertEqual(strong["completeness_score"], 100)
        self.assertEqual(strong["rating"], "Strong Portfolio Signal")
        self.assertTrue(strong["has_github"])
        self.assertTrue(strong["has_github_repo"])
        self.assertTrue(strong["has_linkedin"])
        self.assertTrue(strong["has_portfolio_or_docs"])
        self.assertEqual(strong["categories"]["GitHub"], 2)
        self.assertEqual(strong["categories"]["LinkedIn"], 1)

        broken_text = """
        GitHub: https://github.com/
        LinkedIn: https://linkedin.com/in/
        Placeholder: https://github.com/your-username
        Bad Scheme: htp://broken.example.com
        """
        weak = validate_portfolio(broken_text, check_reachability=False)
        self.assertEqual(weak["total_links"], 4)
        self.assertEqual(weak["valid_count"], 0)
        self.assertEqual(weak["flagged_count"], 4)
        self.assertEqual(weak["completeness_score"], 0)
        self.assertEqual(weak["rating"], "Needs Link Improvements")

    def test_live_reachability_with_mocked_urlopen(self):
        ok_resp = MagicMock()
        ok_resp.status = 200
        ok_resp.__enter__.return_value = ok_resp
        ok_resp.__exit__.return_value = False

        def fake_urlopen(req, timeout=2.0):
            url = req.full_url
            if "missing-repo" in url:
                raise HTTPError(url, 404, "Not Found", {}, None)
            if "head-blocked" in url:
                if req.get_method() == "HEAD":
                    raise HTTPError(url, 405, "Method Not Allowed", {}, None)
                return ok_resp
            if "timeout-site" in url:
                raise URLError("timed out")
            return ok_resp

        text = """
        https://github.com/alexdev/valid-repo
        https://github.com/alexdev/missing-repo
        https://head-blocked.vercel.app
        https://timeout-site.netlify.app
        """
        with patch("analyzer.portfolio_validator.urlopen", side_effect=fake_urlopen):
            res = validate_portfolio(text, check_reachability=True, timeout=1.5)

        by_url = {item["url"]: item for item in res["links"]}
        self.assertEqual(by_url["https://github.com/alexdev/valid-repo"]["status"], "valid")
        self.assertTrue(by_url["https://github.com/alexdev/valid-repo"]["reachable"])
        self.assertEqual(by_url["https://head-blocked.vercel.app"]["status"], "valid")
        self.assertEqual(by_url["https://github.com/alexdev/missing-repo"]["status"], "broken")
        self.assertEqual(by_url["https://github.com/alexdev/missing-repo"]["http_status"], 404)
        self.assertEqual(by_url["https://timeout-site.netlify.app"]["status"], "unreachable")

    def test_mockable_http_probe_hook_surfaces_repo_signals(self):
        def mock_probe(url, timeout):
            return {
                "reachable": True,
                "status_code": 200,
                "has_readme": True,
                "repo_count": 12,
            }

        res = validate_portfolio("https://github.com/alexdev/ml-pipeline", http_probe=mock_probe)
        self.assertEqual(res["links"][0]["status"], "valid")
        self.assertIn("README detected", res["links"][0]["signal_notes"])
        self.assertIn("12 repositories", res["links"][0]["signal_notes"])

    def test_suggestions_integration_surfaces_link_quality_feedback(self):
        resume_text = """Jane Doe
        jane@example.com | +1 555-234-5678 | https://github.com/your-username
        Skills
        Python, Flask, SQL, Git
        """
        recs = generate_recommendations(resume_text)
        by_section = {block["section"]: block["tips"] for block in recs}
        self.assertIn("Portfolio & Links", by_section)
        self.assertTrue(
            any("Placeholder GitHub username" in item["tip"] for item in by_section["Portfolio & Links"])
        )

    def test_analyze_route_renders_portfolio_audit_card(self):
        client = app.test_client()
        doc = Document()
        for line in [
            "Jane Doe",
            "https://github.com/janedoe/awesome-app",
            "https://linkedin.com/in/jane-doe-eng",
            "Skills",
            "Python, Flask",
        ]:
            doc.add_paragraph(line)
        buf = io.BytesIO()
        doc.save(buf)
        buf.seek(0)

        resp = client.post(
            "/analyze",
            data={"resume": (buf, "resume.docx")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("portfolioAuditCard", html)
        self.assertIn("Portfolio &amp; Link Signal Audit", html)
        self.assertIn("Project Repo Signal", html)


if __name__ == "__main__":
    unittest.main()
