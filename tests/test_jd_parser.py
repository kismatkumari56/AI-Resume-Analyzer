import unittest

from analyzer.jd_parser import parse_job_description
from analyzer.job_matcher import match_resume_to_job


STRUCTURED_SENIOR_JD = """
Senior Backend Engineer
About Us
Founded in 1998, Acme Cloud has been serving enterprise customers for over 25 years.

Required Qualifications
- Minimum 5+ years of experience building scalable web applications in Python and Flask.
- Strong proficiency with PostgreSQL, SQL, and REST API design.
- Bachelor's degree in Computer Science or related technical field.

Preferred Qualifications
- Experience with Kubernetes and Docker is a plus.
- Familiarity with Redis or GraphQL is nice to have.
- Master's degree in Computer Science is preferred.

Benefits & Perks
We offer 401(k), health insurance, and paid time off.
Equal Opportunity Employer: we hire regardless of race, gender, or veteran status.
"""

INLINE_PROSE_JD = """
Junior Full Stack Developer
Required: Python, React, and SQL with 0-2 years of experience. B.Tech or B.S. in Software Engineering.
Nice to have: Docker and AWS exposure. Familiarity with TypeScript is a big plus.
"""

UNSTRUCTURED_JD = """
Looking for a Principal Cloud Architect to join our platform team.
Must have at least 8 years of experience with AWS, Terraform, Kubernetes, and Microservices.
"""


class TestStructuredJdParser(unittest.TestCase):

    def test_empty_or_whitespace_jd_returns_safe_defaults(self):
        for empty in (None, "", "   \n\t "):
            res = parse_job_description(empty)
            self.assertEqual(res["required_skills"], [])
            self.assertEqual(res["preferred_skills"], [])
            self.assertEqual(res["all_skills"], [])
            self.assertIsNone(res["min_experience_years"])
            self.assertEqual(res["education_requirements"], [])
            self.assertEqual(res["seniority_level"], "Unspecified")

    def test_separates_must_have_and_preferred_and_ignores_boilerplate(self):
        parsed = parse_job_description(STRUCTURED_SENIOR_JD)

        # Must-have skills
        for sk in ("Python", "Flask", "PostgreSQL", "SQL", "REST API"):
            self.assertIn(sk, parsed["required_skills"])

        # Preferred / nice-to-have skills
        for sk in ("Kubernetes", "Docker", "Redis", "GraphQL"):
            self.assertIn(sk, parsed["preferred_skills"])
            self.assertNotIn(sk, parsed["required_skills"])

        # Must ignore company history "25 years" and extract 5 years from required section
        self.assertEqual(parsed["min_experience_years"], 5)
        self.assertEqual(parsed["seniority_level"], "Senior")
        self.assertTrue(any("Bachelor's Degree" in edu for edu in parsed["education_requirements"]))
        self.assertTrue(any("Master's Degree" in edu and "Preferred" in edu for edu in parsed["education_requirements"]))
        self.assertTrue(parsed["has_explicit_distinction"])

    def test_inline_prefix_and_sentence_cues(self):
        parsed = parse_job_description(INLINE_PROSE_JD)

        self.assertEqual(set(parsed["required_skills"]), {"Python", "React", "SQL"})
        self.assertEqual(set(parsed["preferred_skills"]), {"Docker", "AWS", "TypeScript"})
        self.assertEqual(parsed["min_experience_years"], 0)
        self.assertEqual(parsed["seniority_level"], "Entry-Level / Junior")
        self.assertTrue(any("Bachelor's Degree" in e for e in parsed["education_requirements"]))

    def test_unstructured_principal_jd_and_duplicate_overlap_precedence(self):
        parsed = parse_job_description(UNSTRUCTURED_JD)
        self.assertEqual(parsed["seniority_level"], "Principal / Architect")
        self.assertEqual(parsed["min_experience_years"], 8)
        self.assertEqual(set(parsed["required_skills"]), {"AWS", "Terraform", "Kubernetes", "Microservices"})
        self.assertEqual(parsed["preferred_skills"], [])

        # Edge case: same skill mentioned in both Required and Preferred -> stays Required only
        overlap_jd = """
        Requirements: Python, SQL
        Nice to have: Python, Docker
        """
        overlap_parsed = parse_job_description(overlap_jd)
        self.assertIn("Python", overlap_parsed["required_skills"])
        self.assertNotIn("Python", overlap_parsed["preferred_skills"])
        self.assertEqual(overlap_parsed["preferred_skills"], ["Docker"])

    def test_weighted_match_scoring_penalizes_missing_required_higher_than_preferred(self):
        jd = """
        Required Skills
        - Python, SQL
        Preferred Qualifications
        - Docker, Kubernetes
        """
        # Candidate A has both Must-Have skills (Python, SQL), missing 2 Preferred
        cand_must_have = match_resume_to_job(["Python", "SQL"], jd)
        # Candidate B has only Preferred skills (Docker, Kubernetes), missing 2 Must-Have
        cand_preferred_only = match_resume_to_job(["Docker", "Kubernetes"], jd)

        # Must-have weight=2, Preferred weight=1 -> total=6
        # Candidate A: (2+2)/6 = 67% vs Candidate B: (1+1)/6 = 33%
        self.assertGreater(cand_must_have["match_percentage"], cand_preferred_only["match_percentage"])
        self.assertEqual(cand_must_have["match_percentage"], 67)
        self.assertEqual(cand_preferred_only["match_percentage"], 33)

        self.assertEqual(set(cand_must_have["matching_required_skills"]), {"Python", "SQL"})
        self.assertEqual(cand_must_have["missing_required_skills"], [])
        self.assertEqual(set(cand_must_have["missing_preferred_skills"]), {"Docker", "Kubernetes"})
        self.assertIn("Weighted skill match", cand_must_have["explanation"])


if __name__ == "__main__":
    unittest.main()
