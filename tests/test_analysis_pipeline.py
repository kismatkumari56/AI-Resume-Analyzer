import json
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from analyzer import analysis_pipeline as pipeline
from analyzer.link_extractor import empty_link_summary
from analyzer.resume_extractor import DocumentExtraction, ExtractionResult
from analyzer.skills_extractor import get_skill_dictionary_manager


class TestAnalysisPipeline(unittest.TestCase):
    def setUp(self):
        raw = "Carlos Mendoza\ncarlos@example.com\nHabilidades\nPython, aprendizaje automatico, trabajo en equipo\n"
        links = empty_link_summary()
        links["github_urls"] = ["https://github.com/example"]
        self.document = DocumentExtraction(ExtractionResult(1, raw, ()), links)
        audit = patch.object(pipeline, "audit_ats_compliance", return_value={})
        audit.start()
        self.addCleanup(audit.stop)

    def test_single_pass_and_input_routing(self):
        names = (
            "extract_skills",
            "calculate_resume_score",
            "generate_recommendations",
            "analyze_keywords",
            "analyze_ats",
            "extract_sections",
            "normalize_multilingual_resume",
            "analyze_readability",
            "generate_roadmap",
            "match_resume_to_job",
        )
        manager = get_skill_dictionary_manager()
        with ExitStack() as stack:
            spies = {
                name: stack.enter_context(
                    patch.object(pipeline, name, wraps=getattr(pipeline, name))
                )
                for name in names
            }
            scan = stack.enter_context(
                patch.object(manager, "extract_skills", wraps=manager.extract_skills)
            )
            context = pipeline.analyze_resume(
                self.document, "sample.docx", job_description="Python"
            )
        for spy in spies.values():
            spy.assert_called_once()
        self.assertEqual(sum(call.args[0] == self.document.text for call in scan.call_args_list), 1)
        self.assertNotEqual(context.original_text, context.normalized_text)
        for name in ("calculate_resume_score", "generate_recommendations", "analyze_ats"):
            self.assertIs(spies[name].call_args.kwargs["extracted_links"], self.document.links)
            self.assertEqual(spies[name].call_args.args[0], context.normalized_text)
        self.assertEqual(
            spies["analyze_keywords"].call_args.args, (context.normalized_text, "Python")
        )
        self.assertIs(
            spies["analyze_keywords"].call_args.kwargs["resume_sections"], context.sections
        )
        self.assertIs(spies["calculate_resume_score"].call_args.kwargs["resume_sections"], context.sections)
        spies["extract_sections"].assert_called_once_with(self.document.text)
        spies["analyze_readability"].assert_called_once_with(self.document.text)
        self.assertIs(spies["generate_roadmap"].call_args.kwargs["found_skills"], context.skills)
        self.assertIs(spies["match_resume_to_job"].call_args.args[0], context.skills)
        self.assertIs(spies["analyze_ats"].call_args.args[1], context.skills)

    def test_translated_skills_and_response_consistency(self):
        context = pipeline.analyze_resume(self.document, "sample.docx")
        api = context.api_payload()
        html = context.template_data()
        self.assertIn("Machine Learning", context.skills)
        self.assertIn("Teamwork", context.skills)
        self.assertEqual(context.skills.count("Python"), 1)
        self.assertIn("Machine Learning", context.score_data["detected_skills"])
        self.assertNotIn("Teamwork", context.score_data["detected_skills"])
        self.assertEqual(api["skills"], html["found_skills"])
        self.assertEqual(api["skills"], context.snapshot()["skills"])
        self.assertEqual(api["skills"], api["report"]["skills"])
        self.assertEqual(json.loads(html["report_json"])["score"], api["score"])
        self.assertEqual(html["resume_text"], self.document.text)
        self.assertNotIn("anonymized", api)

    def test_normalization_failure_keeps_original_inputs(self):
        with patch.object(pipeline, "normalize_multilingual_resume", side_effect=RuntimeError):
            context = pipeline.analyze_resume(self.document, "sample.docx")
        self.assertEqual(context.normalized_text, self.document.text)
        self.assertIn("Python", context.skills)
        self.assertEqual(context.runner.status["multilingual"], "failed")
        self.assertEqual(context.runner.status["score"], "success")

    def test_empty_skill_list_is_reused(self):
        with (
            patch.object(pipeline, "extract_skills", return_value=[]),
            patch("analyzer.multilingual.extract_skills") as repeated,
        ):
            doc = DocumentExtraction(ExtractionResult(1, "Jane Doe", ()), empty_link_summary())
            context = pipeline.analyze_resume(doc, "sample.docx")
        repeated.assert_not_called()
        self.assertEqual(context.skill_count, 0)
        self.assertEqual(context.score_data["breakdown"]["Technical Skills"], 0)

    def test_section_failure_skips_dependents_but_keeps_score(self):
        with (
            patch.object(pipeline, "extract_sections", side_effect=RuntimeError),
            patch.object(pipeline, "analyze_keywords") as keywords,
        ):
            context = pipeline.analyze_resume(self.document, "sample.docx")
        keywords.assert_not_called()
        self.assertEqual(context.runner.status["keyword_analysis"], "skipped")
        self.assertEqual(context.api_payload()["status"], "partial")
        self.assertIsNotNone(context.score_data["score"])
