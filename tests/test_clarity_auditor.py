import io
import unittest

from docx import Document

from app import app
from analyzer.clarity_auditor import audit_resume_clarity


class ClarityAuditorTests(unittest.TestCase):
    """Unit and route tests for Tone, Buzzword & Passive Voice Auditor (Issue #190)."""

    def test_empty_resume_returns_safe_defaults(self):
        result = audit_resume_clarity("")
        self.assertEqual(result["clarity_score"], 0)
        self.assertEqual(result["rating"], "No Content")
        self.assertEqual(result["counts"]["total_issues"], 0)
        self.assertEqual(result["line_suggestions"], [])

    def test_crisp_active_resume_scores_high_without_false_positives(self):
        clean_resume = """Jane Doe
        Skills
        Python, Flask, PostgreSQL, Docker, Kubernetes, Git, Linux

        Experience
        Software Engineer | Acme Corp
        - Built containerized REST APIs in Python and Flask, cutting p95 latency by 35%.
        - Automated CI/CD deployments to Kubernetes, reducing release failures by 50%.
        """
        result = audit_resume_clarity(clean_resume)
        self.assertEqual(result["clarity_score"], 100)
        self.assertEqual(result["rating"], "Crisp & Action-Oriented")
        self.assertEqual(result["counts"]["total_issues"], 0)
        self.assertEqual(result["line_suggestions"], [])

    def test_detects_cliches_passive_voice_and_long_sentences(self):
        weak_resume = (
            "Summary\n"
            "Hardworking team player with synergy and a proven track record.\n"
            "Experience\n"
            "- Was responsible for backend API maintenance across internal teams.\n"
            "- Deployment scripts were developed by the platform squad.\n"
            "- Architected and maintained an end-to-end distributed monitoring pipeline across "
            "multiple regional cloud environments while coordinating weekly cross-functional "
            "stakeholder reviews, database query tuning, alerting rules, and automated release "
            "verification workflows for enterprise customers.\n"
        )
        original_copy = str(weak_resume)
        result = audit_resume_clarity(weak_resume, max_sentence_words=30)

        # Original string never mutated
        self.assertEqual(weak_resume, original_copy)

        self.assertGreaterEqual(result["counts"]["buzzwords"], 3)
        self.assertEqual(result["counts"]["passive_voice"], 2)
        self.assertEqual(result["counts"]["long_sentences"], 1)
        self.assertLess(result["clarity_score"], 70)

        buzz_phrases = {item["phrase"] for item in result["buzzwords"]}
        self.assertIn("hardworking", buzz_phrases)
        self.assertIn("team player", buzz_phrases)
        self.assertIn("synergy", buzz_phrases)

        passive_lines = {item["line_number"] for item in result["passive_constructions"]}
        self.assertEqual(passive_lines, {4, 5})
        self.assertTrue(
            any("Developed" in item["suggestion"] for item in result["passive_constructions"])
        )
        self.assertEqual(result["long_sentences"][0]["line_number"], 6)
        self.assertGreater(result["long_sentences"][0]["word_count"], 30)

    def test_skill_csv_list_does_not_trigger_long_sentence_false_positive(self):
        resume_with_many_skills = (
            "Skills\n"
            "Python, Java, C++, JavaScript, TypeScript, Go, Rust, HTML, CSS, React, Angular, "
            "Vue, Flask, Django, FastAPI, PostgreSQL, MongoDB, Redis, Docker, Kubernetes, AWS, Git, Linux, Jira, Postman, Selenium, GraphQL, REST API, Microservices, Scrum, Agile\n"
        )
        result = audit_resume_clarity(resume_with_many_skills)
        self.assertEqual(result["counts"]["long_sentences"], 0)
        self.assertEqual(result["clarity_score"], 100)

    def test_analyze_route_renders_clarity_audit_card(self):
        client = app.test_client()
        doc = Document()
        for line in [
            "Jane Doe",
            "Summary",
            "Hardworking team player focused on synergy.",
            "Experience",
            "- Was responsible for Flask API services.",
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
        self.assertIn("clarityAuditCard", html)
        self.assertIn("Tone, Buzzword &amp; Clarity Audit", html)
        self.assertIn("Line-Level Clarity Suggestions", html)


if __name__ == "__main__":
    unittest.main()
