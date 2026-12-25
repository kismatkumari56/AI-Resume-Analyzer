import unittest
from unittest.mock import Mock

from analyzer.analyzer_runner import AnalyzerRunner
from analyzer.report_generator import build_report, build_txt_report
from analyzer.roadmap_generator import generate_roadmap


class TestAnalyzerResilience(unittest.TestCase):
    def test_empty_and_zero_are_successful(self):
        runner = AnalyzerRunner()
        self.assertEqual(runner.run("skills", list), [])
        self.assertEqual(runner.run("score", int, requires=("skills",)), 0)
        self.assertEqual(runner.status, {"skills": "success", "score": "success"})
        self.assertEqual(runner.warnings, [])

    def test_dependency_skip_and_private_logs(self):
        runner = AnalyzerRunner()
        dependent = Mock()
        with self.assertLogs("analyzer.analyzer_runner", level="WARNING") as logs:
            self.assertIsNone(runner.run("skill_gap", Mock(side_effect=RuntimeError("private"))))
        runner.run("seniority_analysis", dependent, requires=("skill_gap",))
        dependent.assert_not_called()
        self.assertEqual(runner.status["seniority_analysis"], "skipped")
        self.assertEqual(runner.warnings[-1]["dependencies"], ["skill_gap"])
        self.assertIn("RuntimeError", str(logs.output))
        self.assertNotIn("private", str(logs.output) + str(runner.warnings))
        self.assertEqual(runner.run("timeline", list), [])

    def test_critical_errors_propagate(self):
        for stage in ("document", "score"):
            with self.assertRaises(ValueError):
                AnalyzerRunner().run(stage, Mock(side_effect=ValueError()))

    def test_missing_skills_are_not_an_empty_skills_list(self):
        def categories(skills):
            roadmap = generate_roadmap(90, found_skills=skills)
            return {task["category"] for task in roadmap["all_tasks"]}

        self.assertIn("Technical Skills", categories([]))
        self.assertNotIn("Technical Skills", categories(None))

    def test_partial_text_report(self):
        data = {
            "score": 73, "skills": None, "suggestions": None, "recommendations": None,
            "warnings": [{"message": "Skills are unavailable."}],
        }
        text = build_txt_report(data)
        self.assertIn("73 / 100", text)
        self.assertIn("Skills are unavailable.", text)
        self.assertNotIn("No matching skills", text)
        self.assertNotIn("No recommendations needed", text)

    def test_partial_pdf_report(self):
        data = {
            "score": 73, "skills": None, "suggestions": None,
            "warnings": [{"message": "Skills are unavailable."}],
        }
        self.assertTrue(build_report(data).startswith(b"%PDF"))
