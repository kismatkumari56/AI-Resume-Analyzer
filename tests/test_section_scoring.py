import unittest
from unittest.mock import patch

from analyzer.resume_scorer import calculate_resume_score
from analyzer.section_detector import extract_sections


class SectionScoringTests(unittest.TestCase):
    def test_incidental_mentions_do_not_score(self):
        text = (
            "My experience includes education projects for university students.\n"
            "I wrote a summary of internship skills and shared the project on GitHub."
        )
        result = calculate_resume_score(text, include_spans=True)
        for name in ("Professional Summary", "Education", "Experience", "Projects", "Readability"):
            self.assertEqual(result["breakdown"][name], 0)
            self.assertEqual(result["category_details"][name]["status"], "missing")
        self.assertEqual(result["category_details"]["Readability"]["text_spans"], [])

    def test_heading_variations_and_evidence(self):
        for title in ("Work Experience", "Professional Experience", "Internships"):
            with self.subTest(title=title):
                text = (
                    "I have experience in education.\r\nAcademic Background\r\nB.E.\r\n"
                    f"{title}\r\nDeveloper\r\nProjects:\r\nPortfolio"
                )
                result = calculate_resume_score(text, include_spans=True)
                scores = result["breakdown"]
                self.assertEqual(scores["Experience"], 15)
                self.assertEqual(scores["Education"], 15)
                self.assertEqual(scores["Projects"], 20)
                self.assertEqual(scores["Readability"], 5)
                spans = result["category_details"]["Readability"]["text_spans"]
                self.assertEqual([text[a:b] for a, b in spans], ["Academic Background", title, "Projects:"])

    def test_empty_and_partially_structured_input(self):
        for text in (None, "", "   "):
            self.assertEqual(calculate_resume_score(text)["score"], 0)
        scores = calculate_resume_score(
            "Career Objective\nBuild education projects.\nEducation\nProjects\n"
        )["breakdown"]
        self.assertEqual(scores["Professional Summary"], 10)
        self.assertEqual(scores["Education"], 0)
        self.assertEqual(scores["Projects"], 0)
        self.assertEqual(scores["Experience"], 0)

    def test_precomputed_sections_are_authoritative(self):
        text = "Professional Summary\nI build tools.\nProjects\nPortfolio"
        expected = calculate_resume_score(text)
        sections = extract_sections(text)
        with patch("analyzer.resume_scorer.extract_sections") as detect:
            self.assertEqual(calculate_resume_score(text, resume_sections=sections), expected)
            self.assertEqual(calculate_resume_score(text, resume_sections={})["breakdown"]["Projects"], 0)
            detect.assert_not_called()
