"""Offline unit tests for analyzer.claim_verifier (Issue #134)."""

import unittest

from analyzer.claim_verifier import audit_portfolio_links, verify_claims
from analyzer.report_generator import build_report, build_txt_report


class TestClaimVerifier(unittest.TestCase):
    def test_all_skills_backed_by_evidence(self):
        sections = {
            "skills": "Python, Docker, PostgreSQL, React",
            "experience": "Built REST APIs in Python and PostgreSQL. Deployed microservices with Docker.",
            "projects": "Task Tracker: Interactive frontend built with React.",
            "certifications": "",
        }
        links = {
            "links": [
                {"uri": "https://github.com/trunal/task-tracker", "category": "github", "is_valid": True},
            ]
        }
        result = verify_claims(
            found_skills=["Python", "Docker", "PostgreSQL", "React"],
            resume_sections=sections,
            extracted_links=links,
        )
        self.assertEqual(result["grounding_score"], 100.0)
        self.assertEqual(result["skill_grounding_percentage"], 100.0)
        self.assertEqual(result["rating"], "Strongly Grounded")
        self.assertEqual(result["evidence_backed_count"], 4)
        self.assertEqual(result["unverified_count"], 0)
        self.assertEqual(result["link_audit"]["total_issues"], 0)

    def test_mixed_backed_and_orphan_skills(self):
        sections = {
            "skills": "Python, Kubernetes, Rust, Terraform",
            "experience": "Automated CI/CD pipelines using Python and k8s.",
            "projects": "",
            "certifications": "AWS Certified",
        }
        result = verify_claims(
            found_skills=["Python", "Kubernetes", "Rust", "Terraform"],
            resume_sections=sections,
        )
        self.assertEqual(result["evidence_backed_count"], 2)  # Python + k8s alias -> Kubernetes
        self.assertEqual(result["unverified_claims"], ["Rust", "Terraform"])
        self.assertEqual(result["skill_grounding_percentage"], 50.0)
        self.assertEqual(result["grounding_score"], 50.0)
        self.assertEqual(result["rating"], "Weakly Grounded")
        self.assertTrue(any("Rust" in rec for rec in result["recommendations"]))

    def test_certification_only_evidence_marked_moderate(self):
        sections = {
            "certifications": "Completed Amazon Web Services Solutions Architect certificate.",
        }
        result = verify_claims(["AWS"], resume_sections=sections)
        self.assertEqual(result["evidence_backed_count"], 1)
        self.assertEqual(result["evidence_backed"][0]["evidence_sections"], ["certifications"])
        self.assertEqual(result["evidence_backed"][0]["strength"], "moderate")

    def test_boundary_safe_special_character_skills(self):
        sections = {
            "experience": "Developed low-latency services in C++ and C# on .NET 8.",
            "projects": "Backend API with Node.js.",
        }
        result = verify_claims(["C++", "C#", ".NET", "Node.js", "Go"], resume_sections=sections)
        backed = {item["skill"] for item in result["evidence_backed"]}
        self.assertEqual(backed, {"C++", "C#", ".NET", "Node.js"})
        self.assertEqual(result["unverified_claims"], ["Go"])

    def test_link_audit_flags_placeholders_http_and_unlinked_projects(self):
        extracted_links = {
            "links": [
                {"uri": "http://localhost:3000/demo", "category": "other", "is_valid": True},
                {"uri": "https://example.com/project", "category": "portfolio", "is_valid": True},
                {"uri": "http://my-portfolio-site.dev", "category": "portfolio", "is_valid": True},
            ]
        }
        projects_text = "AI Resume Analyzer\n- Built Flask web app for resume scoring."
        audit = audit_portfolio_links(extracted_links=extracted_links, projects_text=projects_text)

        self.assertEqual(len(audit["placeholder_urls"]), 2)
        self.assertEqual(len(audit["insecure_http_urls"]), 1)
        self.assertFalse(audit["has_unlinked_projects"])  # my-portfolio-site.dev exists as non-placeholder

    def test_unlinked_projects_detected_when_no_project_urls(self):
        projects_text = "Smart Attendance System\n- Built computer vision model in Python."
        audit = audit_portfolio_links(extracted_links=None, projects_text=projects_text)
        self.assertTrue(audit["has_unlinked_projects"])
        self.assertIn("Smart Attendance System", audit["unlinked_project_claims"])

    def test_empty_skills_returns_zero_score(self):
        result = verify_claims([], resume_sections={})
        self.assertEqual(result["grounding_score"], 0.0)
        self.assertEqual(result["rating"], "No Skills Detected")
        self.assertEqual(result["total_skills"], 0)

    def test_report_generator_includes_claim_verification(self):
        cv = verify_claims(
            ["Python", "GraphQL"],
            resume_sections={"experience": "Built backend services in Python."},
        )
        data = {
            "score": 78,
            "breakdown": {"Skills": 22},
            "skills": ["Python", "GraphQL"],
            "suggestions": [],
            "claim_verification": cv,
        }
        txt = build_txt_report(data)
        self.assertIn("SKILL-TO-EVIDENCE CLAIM GROUNDING", txt)
        self.assertIn("GraphQL", txt)
        pdf_bytes = build_report(data)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
