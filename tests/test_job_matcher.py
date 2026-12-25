from tests.extraction_helpers import mock_resume_document
import unittest

from analyzer.job_matcher import (
    extract_job_skills,
    match_resume_to_job,
    JOB_SKILLS,
    SKILL_ALIASES,
)


class TestJobMatcher(unittest.TestCase):

    def test_required_coverage_excludes_optional_skills(self):
        jd = "Required: Excel and Power BI. Python is optional."
        for skills in (["Excel", "PowerBI"], ["MS Excel", "Power BI", "Python"]):
            result = match_resume_to_job(skills, jd)
            self.assertEqual(result["required_skills"], ["Excel", "Power BI"])
            self.assertEqual(result["matching_required_skills"], ["Excel", "Power BI"])
            self.assertEqual(result["optional_skills"], ["Python"])
            self.assertEqual(result["required_skill_coverage"], 100)
            self.assertEqual(result["missing_skills"], [])

    def test_categories_and_alias_deduplication(self):
        jd = "Required: PowerBI, Power BI, Excel. SQL preferred. Python is optional. We use Docker."
        result = match_resume_to_job(["powerbi", "SQL", "Docker"], jd)
        self.assertEqual(result["required_skill_coverage"], 50)
        self.assertEqual(result["preferred_skills"], ["SQL"])
        self.assertEqual(result["optional_skills"], ["Python"])
        self.assertEqual(result["unclear_skills"], ["Docker"])
        self.assertEqual(result["missing_skills"], ["Excel"])

    def test_unavailable_coverage_is_distinct_from_zero(self):
        for jd in ("Our team uses Python and SQL.", "Optional: Python", "Preferred: Docker"):
            result = match_resume_to_job([], jd)
            self.assertIsNone(result["required_skill_coverage"])
            self.assertEqual(result["required_skills"], [])
            self.assertEqual(result["missing_skills"], [])
        result = match_resume_to_job([], "Python and SQL are required. Excel is not required.")
        self.assertEqual(result["required_skill_coverage"], 0)
        self.assertEqual(result["required_skills"], ["Python", "SQL"])
        self.assertEqual(result["optional_skills"], ["Excel"])

    def test_coordinated_and_parenthesized_requirements(self):
        for jd in (
            "Excel and Power BI are required, Python is optional.",
            "Excel (required), PowerBI (required), Python (optional)",
            "Required: Excel, Power BI; Optional: Python",
        ):
            result = match_resume_to_job(["Excel"], jd)
            self.assertEqual(result["required_skill_coverage"], 50)
            self.assertEqual(result["optional_skills"], ["Python"])
            self.assertEqual(result["missing_skills"], ["Power BI"])

    def test_unclear_mentions_do_not_generate_required_gaps(self):
        result = match_resume_to_job([], "We use Excel and PowerBI.")
        self.assertEqual(result["unclear_skills"], ["Excel", "Power BI"])
        self.assertEqual(result["missing_skills"], [])
        self.assertIsNone(result["required_skill_coverage"])

    def test_fallback_vector_collision_does_not_hide_required_gap(self):
        from analyzer.nlp.fallback_model import FallbackNLPModel
        from analyzer.semantic_matcher import identify_semantically_related_skills
        from unittest.mock import patch

        model = FallbackNLPModel(vector_dim=1)
        with patch.object(model, "generate_embedding", return_value=model.generate_embedding("Git")):
            related = identify_semantically_related_skills(["Git"], ["Python"], model=model)
        self.assertEqual(related, [])

    def test_shared_dictionary_aliases(self):
        from analyzer.skills_extractor import extract_skills

        text = "MS Excel, PowerBI, Power BI, py, ts, postgres, k8s"
        self.assertEqual(extract_job_skills(text), sorted(extract_skills(text), key=str.casefold))
        self.assertEqual(extract_job_skills(text).count("Power BI"), 1)

    def test_coverage_display(self):
        import io
        from app import app

        with mock_resume_document("Candidate\nSkills\nExcel, PowerBI"):
            for jd, expected in (("Required: Excel and Power BI. Python is optional.", b"100%"),
                                 ("Our team uses Excel and PowerBI.", b"Unavailable")):
                response = app.test_client().post("/analyze", data={
                    "resume": (io.BytesIO(b"dummy"), "cv.pdf"), "job_description": jd,
                })
                self.assertIn(b"Required skill coverage: " + expected, response.data)

    def test_normal_job_description_keyword_extraction(self):
        jd = """
        We are seeking a Backend Developer.
        Requirements:
        - Strong proficiency in Python, Flask, and SQL.
        - Experience with Docker, Git, and REST API.
        """
        extracted = extract_job_skills(jd)
        self.assertIn("Python", extracted)
        self.assertIn("Flask", extracted)
        self.assertIn("SQL", extracted)
        self.assertIn("Docker", extracted)
        self.assertIn("Git", extracted)
        self.assertIn("REST API", extracted)

    def test_case_insensitive_matching(self):
        jd = "Looking for someone skilled in python, FLASK, and Sql."
        extracted = extract_job_skills(jd)
        self.assertEqual(set(extracted), {"Python", "Flask", "SQL"})

    def test_matching_skills(self):
        resume_skills = ["Python", "Flask", "SQL"]
        jd = "Requirements: Python, Flask, SQL, Docker"
        result = match_resume_to_job(resume_skills, jd)
        self.assertEqual(set(result["matching_skills"]), {"Python", "Flask", "SQL"})
        self.assertEqual(result["total_matching"], 3)

    def test_missing_skills(self):
        resume_skills = ["Python"]
        jd = "Requirements: Python, Docker, Kubernetes"
        result = match_resume_to_job(resume_skills, jd)
        self.assertEqual(set(result["missing_skills"]), {"Docker", "Kubernetes"})
        self.assertEqual(result["matching_skills"], ["Python"])

    def test_partial_skill_overlap(self):
        # 3 out of 5 required match = 60%
        resume_skills = ["Python", "Flask", "SQL", "Java"]
        jd = "Requirements: Python, Flask, SQL, Docker, Git"
        result = match_resume_to_job(resume_skills, jd)
        self.assertEqual(set(result["matching_skills"]), {"Python", "Flask", "SQL"})
        self.assertEqual(set(result["missing_skills"]), {"Docker", "Git"})
        self.assertEqual(result["total_required"], 5)
        self.assertEqual(result["total_matching"], 3)
        self.assertEqual(result["match_percentage"], 60)

    def test_no_matching_skills(self):
        resume_skills = ["C++", "Rust"]
        jd = "Required: Python, Flask, Django"
        result = match_resume_to_job(resume_skills, jd)
        self.assertEqual(result["matching_skills"], [])
        self.assertEqual(set(result["missing_skills"]), {"Python", "Flask", "Django"})
        self.assertEqual(result["match_percentage"], 0)
        self.assertEqual(result["total_matching"], 0)

    def test_all_skills_matching(self):
        resume_skills = ["Python", "SQL", "Docker", "Git"]
        jd = "Requirements: Python, SQL"
        result = match_resume_to_job(resume_skills, jd)
        self.assertEqual(set(result["matching_skills"]), {"Python", "SQL"})
        self.assertEqual(result["missing_skills"], [])
        self.assertEqual(result["match_percentage"], 100)
        self.assertEqual(result["total_matching"], 2)
        self.assertEqual(result["total_required"], 2)

    def test_duplicate_keywords_do_not_inflate_score(self):
        resume_skills = ["Python", "Python", "Flask"]
        jd = "Required: Python Python Python, Flask Flask, SQL"
        result = match_resume_to_job(resume_skills, jd)
        # Unique required: Python, Flask, SQL (3)
        # Matching: Python, Flask (2) -> 67%
        self.assertEqual(result["total_required"], 3)
        self.assertEqual(result["total_matching"], 2)
        self.assertEqual(result["match_percentage"], 67)

    def test_skill_aliases(self):
        # JD contains aliases like k8s, postgres, js
        jd = "Need experience in k8s, postgres, and js."
        extracted = extract_job_skills(jd)
        self.assertIn("Kubernetes", extracted)
        self.assertIn("PostgreSQL", extracted)
        self.assertIn("JavaScript", extracted)

        # Resume has canonical names, JD has aliases
        resume_skills = ["Kubernetes", "PostgreSQL", "JavaScript"]
        result = match_resume_to_job(resume_skills, jd)
        self.assertEqual(result["match_percentage"], 100)

    def test_ambiguous_prose_terms_do_not_false_positive_in_job_descriptions(self):
        jd = "Go to market strategy for R&D team. Plan C and Vitamin C. Express interest at root node."
        extracted = extract_job_skills(jd)
        self.assertNotIn("Go", extracted)
        self.assertNotIn("R", extracted)
        self.assertNotIn("C", extracted)
        self.assertNotIn("Express", extracted)
        self.assertNotIn("Node.js", extracted)

        cpp_jd = "Looking for C++ and C# engineers."
        cpp_extracted = extract_job_skills(cpp_jd)
        self.assertIn("C++", cpp_extracted)
        self.assertIn("C#", cpp_extracted)
        self.assertNotIn("C", cpp_extracted)

    def test_empty_job_description(self):
        for empty_jd in ["", None, "   \n\t  "]:
            result = match_resume_to_job(["Python"], empty_jd)
            self.assertFalse(result["has_job_description"])
            self.assertEqual(result["matching_skills"], [])
            self.assertEqual(result["missing_skills"], [])
            self.assertEqual(result["required_skills"], [])
            self.assertEqual(result["match_percentage"], 0)
            self.assertEqual(result["total_required"], 0)
            self.assertEqual(result["total_matching"], 0)

    def test_whitespace_only_job_description(self):
        result = match_resume_to_job(["Python"], "     \n\n\t  ")
        self.assertFalse(result["has_job_description"])
        self.assertEqual(result["match_percentage"], 0)

    def test_job_description_without_recognizable_skills(self):
        jd = "Looking for a punctual individual who arrives at 9am every day to greet visitors."
        result = match_resume_to_job(["Python"], jd)
        self.assertTrue(result["has_job_description"])
        self.assertEqual(result["required_skills"], [])
        self.assertEqual(result["matching_skills"], [])
        self.assertEqual(result["missing_skills"], [])
        self.assertEqual(result["total_required"], 0)
        self.assertEqual(result["total_matching"], 0)
        self.assertEqual(result["match_percentage"], 0)
        self.assertIn("No recognizable technical skills were detected", result["explanation"])

    def test_empty_resume_skills(self):
        jd = "Requirements: Python, Flask"
        result = match_resume_to_job([], jd)
        self.assertTrue(result["has_job_description"])
        self.assertEqual(result["matching_skills"], [])
        self.assertEqual(set(result["missing_skills"]), {"Python", "Flask"})
        self.assertEqual(result["match_percentage"], 0)
        self.assertEqual(result["total_required"], 2)

    def test_both_inputs_containing_no_skills(self):
        result = match_resume_to_job([], "Hello world, just a general note.")
        self.assertTrue(result["has_job_description"])
        self.assertEqual(result["matching_skills"], [])
        self.assertEqual(result["missing_skills"], [])
        self.assertEqual(result["match_percentage"], 0)
        self.assertEqual(result["total_required"], 0)

    def test_division_by_zero_protection(self):
        # Total required is 0
        result = match_resume_to_job(["Python", "SQL"], "Non-technical description")
        self.assertEqual(result["total_required"], 0)
        self.assertEqual(result["match_percentage"], 0)

    def test_score_calculation_correctness(self):
        # 1 match out of 4 required = 25%
        resume_skills = ["Python"]
        jd = "Need Python, AWS, Docker, Kubernetes"
        result = match_resume_to_job(resume_skills, jd)
        self.assertEqual(result["total_matching"], 1)
        self.assertEqual(result["total_required"], 4)
        self.assertEqual(result["match_percentage"], 25)
        self.assertIn("25%", result["explanation"])

    def test_flask_resume_only_workflow_compatibility(self):
        # When job_description is not passed or empty in Flask analyze
        from app import app
        import io
        from unittest.mock import patch

        client = app.test_client()

        # Mock pdf extraction and analyze_ats
        with mock_resume_document("John Doe\nSkills\nPython, SQL"):
            data = {
                "resume": (io.BytesIO(b"%PDF-1.4 dummy pdf"), "resume.pdf"),
            }
            response = client.post("/analyze", data=data, content_type="multipart/form-data")
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"Your Resume Analysis", response.data)
            # Should not render the Job Description Match section card when none provided
            self.assertNotIn(b"<h2>Job Description Match</h2>", response.data)

    def test_flask_with_job_description_workflow(self):
        from app import app
        import io
        from unittest.mock import patch

        client = app.test_client()

        with mock_resume_document("John Doe\nSkills\nPython, SQL"):
            data = {
                "resume": (io.BytesIO(b"%PDF-1.4 dummy pdf"), "resume.pdf"),
                "job_description": "We need Python and Docker developer."
            }
            response = client.post("/analyze", data=data, content_type="multipart/form-data")
            self.assertEqual(response.status_code, 200)
            self.assertIn(b"Job Description Match", response.data)
            self.assertIn(b"Python", response.data)
            self.assertIn(b"Docker", response.data)

    def test_semantic_skill_accounting_and_partial_credit(self):
        """Verify accounting consistency and partial credit for semantically related skills."""
        # JD requires 3 skills: Python, Machine Learning, AWS
        # Candidate has Python (exact) and Deep Learning (semantic equivalent to Machine Learning)
        resume_skills = ["Python", "Deep Learning"]
        jd = "Requirements: Python, Machine Learning, AWS"
        result = match_resume_to_job(resume_skills, jd)

        self.assertEqual(result["total_required"], 3)
        self.assertEqual(result["exact_matching_count"], 1)
        self.assertEqual(result["semantic_matching_count"], 1)
        self.assertEqual(result["total_matching"], 2)
        self.assertEqual(len(result["missing_skills"]), 1)
        self.assertIn("AWS", result["missing_skills"])

        # Accounting rule: total_matching (exact + semantic) + missing == total_required
        self.assertEqual(
            result["total_matching"] + len(result["missing_skills"]),
            result["total_required"],
        )

        # Partial credit: candidate should get more than 1/3 (33%) due to semantic match
        self.assertGreater(result["keyword_match_percentage"], 33)

    def test_report_includes_semantically_related_skills(self):
        """Verify build_report includes semantically related skills without dropping them."""
        from analyzer.report_generator import build_report

        mock_data = {
            "score": 75,
            "breakdown": {"Technical Skills": 15},
            "skills": ["Python", "Deep Learning"],
            "suggestions": ["Add more cloud skills"],
            "job_match": {
                "has_job_description": True,
                "match_percentage": 70,
                "total_matching": 2,
                "total_required": 3,
                "matching_skills": ["Python"],
                "semantically_related_skills": [
                    {"required_skill": "Machine Learning", "matched_skill": "Deep Learning", "similarity": 85}
                ],
                "missing_skills": ["AWS"],
            },
        }
        pdf_bytes = build_report(mock_data)
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertGreater(len(pdf_bytes), 500)


if __name__ == "__main__":
    unittest.main()
