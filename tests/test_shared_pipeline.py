"""Comprehensive tests for the Shared Resume Analysis Pipeline (Issue #125).

Covers:
- Pipeline execution, ordering, context population, and error semantics.
- Empty section heading consistency and heading variation parity.
- None vs empty precomputed mapping behavior (`skills=[]`, `resume_sections={}`).
- Exact extraction call counts across pipeline stages.
- Request-scoped isolation across concurrent and consecutive runs.
- Required-stage failure propagation and link-hook signature compatibility.
- Backward compatibility of existing direct analyzer callers.
- Flask /analyze and /api/analyze integration (when Flask/document deps are installed).
"""

from concurrent.futures import ThreadPoolExecutor
import io
import os
import py_compile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import analyzer.ats_checker as ats_checker
import analyzer.project_checker as project_checker
import analyzer.section_quality as section_quality
import analyzer.suggestions as suggestions_mod
from analyzer.ats_checker import analyze_ats
from analyzer.context import AnalysisContext
from analyzer.pipeline import EmptyResumeTextError, run_analysis_pipeline
from analyzer.project_checker import check_project_descriptions
from analyzer.resume_scorer import calculate_resume_score
from analyzer.roadmap_generator import generate_roadmap
from analyzer.section_detector import (
    detect_present_headings,
    extract_sections,
)
from analyzer.section_quality import analyze_section_quality
from analyzer.skills_extractor import (
    extract_skills,
    filter_skills_in_text,
    get_skill_dictionary_manager,
)
from analyzer.suggestions import generate_recommendations

try:
    from docx import Document
    from app import app as flask_app

    APP_AVAILABLE = True
except ImportError:
    Document = None
    flask_app = None
    APP_AVAILABLE = False


SAMPLE_RESUME_A = """Jane Doe
jane.doe@example.com | +1 555-234-5678 | github.com/janedoe | linkedin.com/in/janedoe

PROFESSIONAL SUMMARY
Backend developer experienced in building scalable APIs and cloud services.

SKILLS
Python, Flask, SQL, Docker, Git, Communication

EDUCATION
B.Tech in Computer Science, Example University, 2020 - 2024

WORK EXPERIENCE
Backend Engineer Intern, Acme Corp (Jun 2023 - Aug 2023)
- Built REST APIs with Python and Flask reducing latency by 30%
- Deployed containerized services using Docker

PROJECTS
Resume Analyzer
- Developed a resume evaluation service using Python, Flask, and SQL to help 500 users.

CERTIFICATIONS
AWS Certified Developer

ACHIEVEMENTS
Won 1st place in University Hackathon 2023
"""

SAMPLE_RESUME_B = """Alex Smith
alex.smith@example.com | +1 555-987-6543

SKILLS
React, TypeScript, HTML, CSS

EDUCATION
B.S. Software Engineering, North College, 2021 - 2025
"""

SAMPLE_RESUME_C = """Priya Nair
priya@example.com | +1 555-321-7788

SUMMARY
Data analyst focused on analytics pipelines and dashboards.

SKILLS
Pandas, NumPy, Tableau, PostgreSQL

PROJECTS
Sales Dashboard
- Built analytics dashboards with Tableau and PostgreSQL for 200 internal users.
"""


class TestSharedPipelineExecution(unittest.TestCase):

    def test_complete_pipeline_execution_and_context_population(self):
        """Pipeline runs end-to-end and populates a fresh AnalysisContext."""
        result = run_analysis_pipeline(
            resume_text=SAMPLE_RESUME_A,
            job_description="Seeking Python, Flask, and Kubernetes developer.",
            target_role="Backend Developer",
        )

        ctx = result["context"]
        self.assertIsInstance(ctx, AnalysisContext)
        self.assertFalse(hasattr(ctx, "intermediate_results"))
        self.assertEqual(ctx.original_text, SAMPLE_RESUME_A)
        self.assertEqual(ctx.resume_text, SAMPLE_RESUME_A)
        self.assertIn("Python", ctx.skills)
        self.assertIn("Communication", ctx.skills)
        self.assertNotIn("Communication", ctx.technical_skills)
        self.assertEqual(ctx.contact_info["email"], "jane.doe@example.com")
        self.assertTrue(ctx.contact_info["has_github"])
        self.assertTrue(ctx.contact_info["has_linkedin"])
        self.assertEqual(ctx.resume_score, result["resume_score"])
        self.assertEqual(ctx.score_breakdown, result["score_breakdown"])
        self.assertIsInstance(ctx.resume_sections, dict)
        self.assertIsInstance(ctx.present_headings, set)
        self.assertIn("skills", ctx.present_headings)
        self.assertIsInstance(ctx.recommendations, list)
        self.assertIsInstance(ctx.ats_result, dict)
        self.assertIsInstance(ctx.section_quality, dict)
        self.assertIsInstance(ctx.project_analysis, dict)
        self.assertIsInstance(ctx.action_verb_analysis, dict)
        self.assertIsInstance(ctx.readability_analysis, dict)
        self.assertIsInstance(ctx.timeline_analysis, dict)
        self.assertIsInstance(ctx.certifications, list)
        self.assertIsInstance(ctx.achievements, list)
        self.assertIsInstance(ctx.job_match, dict)
        self.assertIsInstance(ctx.duplicate_analysis, dict)
        self.assertIsInstance(ctx.skill_gap, dict)
        self.assertIsInstance(ctx.roadmap, dict)
        self.assertEqual(ctx.skill_gap["target_role"], "Backend Developer")
        self.assertEqual(ctx.roadmap["target_role"], "Backend Developer")

        for report_key in (
            "score",
            "breakdown",
            "skills",
            "suggestions",
            "section_quality",
            "project_analysis",
            "action_verbs",
            "readability",
            "timeline",
            "certifications",
            "achievements",
            "recommendations",
            "job_match",
            "duplicate_analysis",
            "skill_gap",
            "roadmap",
        ):
            self.assertIn(report_key, result["report"])

    def test_pipeline_execution_order(self):
        """Core primitives run before dependent analyzers, and roadmap runs last."""
        call_order = []

        def wrap(name, fn):
            def _inner(*args, **kwargs):
                call_order.append(name)
                return fn(*args, **kwargs)
            return _inner

        hooks = {
            "extract_sections": wrap("extract_sections", extract_sections),
            "extract_skills": wrap("extract_skills", extract_skills),
            "calculate_resume_score": wrap("calculate_resume_score", calculate_resume_score),
            "generate_recommendations": wrap("generate_recommendations", generate_recommendations),
            "analyze_ats": wrap("analyze_ats", analyze_ats),
            "analyze_section_quality": wrap("analyze_section_quality", analyze_section_quality),
            "check_project_descriptions": wrap("check_project_descriptions", check_project_descriptions),
            "generate_roadmap": wrap("generate_roadmap", generate_roadmap),
        }

        run_analysis_pipeline(resume_text=SAMPLE_RESUME_A, hooks=hooks)

        self.assertLess(call_order.index("extract_sections"), call_order.index("calculate_resume_score"))
        self.assertLess(call_order.index("extract_sections"), call_order.index("generate_recommendations"))
        self.assertLess(call_order.index("extract_sections"), call_order.index("analyze_ats"))
        self.assertLess(call_order.index("extract_sections"), call_order.index("analyze_section_quality"))
        self.assertLess(call_order.index("extract_sections"), call_order.index("check_project_descriptions"))
        self.assertLess(call_order.index("extract_skills"), call_order.index("calculate_resume_score"))
        self.assertLess(call_order.index("extract_skills"), call_order.index("generate_recommendations"))
        self.assertLess(call_order.index("extract_skills"), call_order.index("analyze_ats"))
        self.assertEqual(call_order[-1], "generate_roadmap")

    def test_missing_optional_inputs_and_optional_link_failure_do_not_crash(self):
        """Missing optional fields and failing optional link extraction are handled safely."""
        failing_links = MagicMock(side_effect=RuntimeError("corrupt annotations"))
        partial_scorer = MagicMock(return_value={"score": 42, "breakdown": {"Technical Skills": 10}})

        result = run_analysis_pipeline(
            resume_text=SAMPLE_RESUME_B,
            filepath="dummy.pdf",
            job_description=None,
            target_role="",
            hooks={
                "extract_resume_links": failing_links,
                "calculate_resume_score": partial_scorer,
            },
        )

        ctx = result["context"]
        self.assertEqual(ctx.stage_errors.get("extract_resume_links"), "RuntimeError")
        self.assertEqual(ctx.extracted_links["total_count"], 0)
        self.assertEqual(result["resume_score"], 42)
        self.assertEqual(result["category_details"], {})
        self.assertEqual(result["overall_explanation"], "")
        self.assertFalse(result["job_match"]["has_job_description"])

    def test_custom_link_hook_without_fail_silently_parameter_is_supported(self):
        """extract_resume_links hook accepting only filepath works via _call_stage."""
        seen_paths = []

        def minimal_link_hook(path):
            seen_paths.append(path)
            return {
                "links": [],
                "emails": ["custom@example.com"],
                "linkedin_urls": [],
                "github_urls": [],
                "portfolio_urls": [],
                "phone_numbers": [],
                "embedded_only_links": [],
                "has_embedded_only_links": False,
                "rejected_count": 0,
                "total_count": 1,
            }

        result = run_analysis_pipeline(
            resume_text="Jane Doe\nSKILLS\nPython",
            filepath="sample.pdf",
            hooks={"extract_resume_links": minimal_link_hook},
        )

        self.assertEqual(seen_paths, ["sample.pdf"])
        self.assertEqual(result["contact_info"]["email"], "custom@example.com")
        self.assertEqual(result["context"].stage_errors, {})

    def test_filepath_based_extraction_and_error_propagation(self):
        """Calling run_analysis_pipeline(resume_text=None, filepath=...) extracts text and propagates errors."""
        extracted_sample = "Jane Doe\njane@example.com\nSKILLS\nPython, SQL"
        extractor_spy = MagicMock(return_value=extracted_sample)

        result = run_analysis_pipeline(
            resume_text=None,
            filepath="candidate_resume.pdf",
            hooks={"extract_resume_text": extractor_spy},
        )
        extractor_spy.assert_called_once_with("candidate_resume.pdf")
        self.assertEqual(result["context"].original_text, extracted_sample)
        self.assertEqual(result["resume_text"], extracted_sample)
        self.assertIn("Python", result["skills"])

        with self.assertRaises(EmptyResumeTextError):
            run_analysis_pipeline(
                resume_text=None,
                filepath="blank.pdf",
                hooks={"extract_resume_text": MagicMock(return_value="   ")},
            )

        with self.assertRaises(RuntimeError):
            run_analysis_pipeline(
                resume_text=None,
                filepath="broken.pdf",
                hooks={"extract_resume_text": MagicMock(side_effect=RuntimeError("corrupt file"))},
            )

    def test_internal_type_error_from_hook_is_not_masked_by_call_stage(self):
        """Internal TypeError raised inside a stage hook propagates directly without masking."""
        def buggy_scorer(text, extracted_links=None, skills=None, resume_sections=None):
            raise TypeError("unexpected internal operand type in scorer")

        with self.assertRaisesRegex(TypeError, "unexpected internal operand type in scorer"):
            run_analysis_pipeline(
                resume_text=SAMPLE_RESUME_A,
                hooks={"calculate_resume_score": buggy_scorer},
            )

    def test_partial_mocked_section_mapping_does_not_scan_headings_unnecessarily(self):
        """Partial mapping from custom extract_sections hook skips detect_present_headings."""
        partial_sections = {"skills": "Python, SQL"}
        with patch("analyzer.pipeline.detect_present_headings") as spy_headings:
            result = run_analysis_pipeline(
                resume_text=SAMPLE_RESUME_A,
                hooks={"extract_sections": MagicMock(return_value=partial_sections)},
            )

        spy_headings.assert_not_called()
        self.assertEqual(result["context"].resume_sections, partial_sections)
        self.assertEqual(result["context"].present_headings, {"skills"})
        self.assertEqual(result["ats_result"]["sections_found"], ["skills"])

    def test_required_stage_failure_propagates_and_empty_text_raises(self):
        """Required analyzer failures and empty resume text are never silently swallowed."""
        with self.assertRaises(EmptyResumeTextError):
            run_analysis_pipeline(resume_text="   \n  ")

        with self.assertRaises(ValueError):
            run_analysis_pipeline()

        failing_stages = [
            "extract_sections",
            "extract_skills",
            "calculate_resume_score",
            "generate_recommendations",
            "analyze_keywords",
            "analyze_section_quality",
            "check_project_descriptions",
            "match_resume_to_job",
            "generate_roadmap",
        ]
        for stage in failing_stages:
            with self.subTest(stage=stage):
                with self.assertRaises(RuntimeError):
                    run_analysis_pipeline(
                        resume_text=SAMPLE_RESUME_A,
                        hooks={stage: MagicMock(side_effect=RuntimeError(f"{stage} boom"))},
                    )


class TestEmptyHeadingsAndMappings(unittest.TestCase):

    def test_empty_skills_heading_matches_between_standalone_and_precomputed(self):
        """Empty-body Skills heading is recognized identically standalone and precomputed."""
        text = "Aarav Sharma\nSkills\nEducation\nB.Tech 2024"
        sections = extract_sections(text)
        skills = extract_skills(text)

        rec_standalone = generate_recommendations(text)
        rec_precomp = generate_recommendations(text, resume_sections=sections, found_skills=skills)
        self.assertEqual(rec_standalone, rec_precomp)

        skills_block = next(b for b in rec_precomp if b["section"] == "Skills")
        self.assertIn("Only 0 skill(s) are listed", skills_block["tips"][0]["tip"])

        ats_standalone = analyze_ats(text, skills)
        ats_precomp = analyze_ats(text, skills, resume_sections=sections)
        self.assertEqual(ats_standalone, ats_precomp)
        self.assertIn("skills", ats_precomp["sections_found"])
        self.assertIn("education", ats_precomp["sections_found"])

    def test_heading_variations_match_between_standalone_and_precomputed(self):
        """Markdown headings and aliases supported by section_detector agree across paths."""
        text = (
            "Jane Doe\n"
            "jane@example.com\n"
            "## Skills\n"
            "Python, C++\n"
            "Tech Stack\n"
            "Docker, SQL\n"
            "Academic Background\n"
            "B.Tech CS, 2024\n"
            "Work History\n"
            "Built REST APIs reducing latency by 25%\n"
            "Honors and Awards\n"
            "Won 1st place in Hackathon\n"
        )
        sections = extract_sections(text)
        skills = extract_skills(text)

        self.assertEqual(
            generate_recommendations(text),
            generate_recommendations(text, resume_sections=sections, found_skills=skills),
        )
        self.assertEqual(
            analyze_ats(text, skills),
            analyze_ats(text, skills, resume_sections=sections),
        )
        self.assertIn("skills", analyze_ats(text, skills)["sections_found"])

    def test_numbered_and_markdown_numbered_headings_consistent_across_analyzers(self):
        """Numbered headings (including markdown-numbered) are recognized consistently."""
        text = (
            "Jane Doe\n"
            "jane@example.com\n"
            "1. Skills\n"
            "Python, Flask\n"
            "2. Education\n"
            "B.Tech CS, 2024\n"
            "3. Experience\n"
            "Built REST APIs serving 1000 users\n"
            "## 4. Projects\n"
            "Analyzer built with Python\n"
            "5) **Certifications:**\n"
            "AWS Certified Developer\n"
        )
        sections = extract_sections(text)
        headings = detect_present_headings(text)
        split_secs = suggestions_mod._split_sections(text)
        ats_secs = ats_checker.detect_sections(text)
        skills = extract_skills(text)

        for key in ("skills", "education", "experience", "projects", "certifications"):
            self.assertIn(key, headings)
            self.assertTrue(sections[key])
            self.assertIn(key, ats_secs)

        for key in ("skills", "education", "experience", "projects"):
            self.assertIn(key, split_secs)

        self.assertEqual(
            generate_recommendations(text),
            generate_recommendations(text, resume_sections=sections, found_skills=skills),
        )
        self.assertEqual(
            analyze_ats(text, skills),
            analyze_ats(text, skills, resume_sections=sections),
        )

    def test_experience_and_internships_ordering_consistent_in_recommendations(self):
        """Standalone and precomputed recommendations agree regardless of Experience/Internships order."""
        exp_first = (
            "Jane Doe\njane@example.com\n"
            "Skills\nPython, SQL, Flask, Git\n"
            "Education\nB.Tech 2024\n"
            "Projects\nBuilt app using Python\n"
            "Experience\n"
            "- Worked on billing API 2024\n"
            "- Responsible for payment module\n"
            "Internships\n"
            "- Helped with reporting scripts\n"
            "- Assisted in database cleanup\n"
        )
        intern_first = (
            "Jane Doe\njane@example.com\n"
            "Skills\nPython, SQL, Flask, Git\n"
            "Education\nB.Tech 2024\n"
            "Projects\nBuilt app using Python\n"
            "Internships\n"
            "- Helped with reporting scripts\n"
            "- Assisted in database cleanup\n"
            "Experience\n"
            "- Worked on billing API 2024\n"
            "- Responsible for payment module\n"
        )

        for label, text in (("exp_first", exp_first), ("intern_first", intern_first)):
            with self.subTest(order=label):
                secs = extract_sections(text)
                sk = extract_skills(text)
                standalone = generate_recommendations(text)
                precomputed = generate_recommendations(text, resume_sections=secs, found_skills=sk)
                self.assertEqual(standalone, precomputed)

                exp_block = next(b for b in precomputed if b["section"] == "Experience")
                self.assertEqual(len(exp_block["tips"]), 3)
                if label == "intern_first":
                    self.assertIn("Helped with reporting scripts", exp_block["tips"][0]["tip"])
                else:
                    self.assertIn("Worked on billing API 2024", exp_block["tips"][0]["tip"])

    def test_interleaved_experience_and_internships_preserve_document_order(self):
        """Interleaved repeated Experience/Internships headings match standalone order."""
        exp_interleaved = (
            "Jane Doe\njane@example.com\n"
            "Skills\nPython, SQL, Flask, Git\n"
            "Education\nB.Tech 2024\n"
            "Projects\nBuilt app using Python\n"
            "Experience\n"
            "- Worked on billing API 2024\n\n"
            "Internships\n"
            "- Helped with reporting scripts\n"
            "- Assisted in database cleanup\n\n"
            "Experience\n"
            "- Responsible for auth service\n"
        )
        intern_interleaved = (
            "Jane Doe\njane@example.com\n"
            "Skills\nPython, SQL, Flask, Git\n"
            "Education\nB.Tech 2024\n"
            "Projects\nBuilt app using Python\n"
            "Internships\n"
            "- Helped with reporting scripts\n\n"
            "Experience\n"
            "- Worked on billing API 2024\n"
            "- Responsible for auth service\n\n"
            "Internships\n"
            "- Assisted in database cleanup\n"
        )
        missing_exp = (
            "Jane Doe\njane@example.com\n"
            "Skills\nPython, SQL, Flask, Git\n"
            "Education\nB.Tech 2024\n"
            "Projects\nBuilt app using Python\n"
        )
        empty_exp = (
            "Jane Doe\njane@example.com\n"
            "Skills\nPython, SQL, Flask, Git\n"
            "Education\nB.Tech 2024\n"
            "Experience\n"
            "Internships\n"
            "Projects\nBuilt app using Python\n"
        )

        cases = [
            ("exp_interleaved", exp_interleaved, [
                "Worked on billing API 2024",
                "Helped with reporting scripts",
                "Assisted in database cleanup",
            ]),
            ("intern_interleaved", intern_interleaved, [
                "Helped with reporting scripts",
                "Worked on billing API 2024",
                "Responsible for auth service",
            ]),
            ("missing_exp", missing_exp, None),
            ("empty_exp", empty_exp, None),
        ]

        for label, text, expected_prefixes in cases:
            with self.subTest(case=label):
                secs = extract_sections(text)
                sk = extract_skills(text)
                standalone = generate_recommendations(text)
                precomputed = generate_recommendations(text, resume_sections=secs, found_skills=sk)
                self.assertEqual(standalone, precomputed)

                if expected_prefixes is not None:
                    exp_block = next(b for b in precomputed if b["section"] == "Experience")
                    # First 3 tips are weak-phrase tips in document order (+1 no-numbers tip)
                    for idx, phrase in enumerate(expected_prefixes):
                        self.assertIn(phrase, exp_block["tips"][idx]["tip"])
                else:
                    exp_block = next(b for b in precomputed if b["section"] == "Experience")
                    if label == "missing_exp":
                        self.assertIn("No Experience or Internship section found", exp_block["tips"][0]["tip"])
                    else:
                        self.assertIn("No numbers found", exp_block["tips"][0]["tip"])

    def test_none_vs_empty_skills_precomputed_behavior(self):
        """skills=None falls back to extract_skills, while skills=[] skips extraction."""
        text = "Jane Doe\nSKILLS\nPython, SQL\nPROJECTS\nBuilt API with Python"

        # skills=None falls back to extraction
        with patch("analyzer.suggestions.extract_skills", wraps=extract_skills) as spy_sug, \
             patch("analyzer.section_quality.extract_skills", wraps=extract_skills) as spy_sq, \
             patch("analyzer.project_checker.extract_skills", wraps=extract_skills) as spy_pc:
            generate_recommendations(text, found_skills=None)
            analyze_section_quality(text, skills=None)
            check_project_descriptions(text, skills=None)
            self.assertEqual(spy_sug.call_count, 1)
            self.assertEqual(spy_sq.call_count, 2)
            self.assertEqual(spy_pc.call_count, 1)

        # skills=[] does NOT fall back to extract_skills and treats skills as empty
        with patch("analyzer.suggestions.extract_skills", wraps=extract_skills) as spy_sug, \
             patch("analyzer.section_quality.extract_skills", wraps=extract_skills) as spy_sq, \
             patch("analyzer.project_checker.extract_skills", wraps=extract_skills) as spy_pc:
            score_empty = calculate_resume_score(text, skills=[])
            recs_empty = generate_recommendations(text, found_skills=[])
            sq_empty = analyze_section_quality(text, skills=[])
            pc_empty = check_project_descriptions(text, skills=[])

            self.assertEqual(spy_sug.call_count, 0)
            self.assertEqual(spy_sq.call_count, 0)
            self.assertEqual(spy_pc.call_count, 0)
            self.assertEqual(score_empty["detected_skills"], [])
            self.assertEqual(score_empty["breakdown"]["Technical Skills"], 0)
            self.assertEqual(pc_empty["projects"][0]["technologies"], [])
            self.assertFalse(pc_empty["projects"][0]["has_technologies"])
            proj_rec = next(b for b in recs_empty if b["section"] == "Projects")
            self.assertIn("do not mention any technologies", proj_rec["tips"][0]["tip"])
            self.assertIn("No common technical skills", sq_empty["sections"]["skills"]["gaps"][0])

    def test_none_vs_empty_sections_precomputed_behavior(self):
        """resume_sections=None falls back, while {} and {'projects': ''} do not re-extract."""
        text = (
            "Jane Doe\n"
            "PROJECTS\n"
            "Resume Analyzer | Python\n"
            "Developed an application to parse resumes."
        )

        # None -> fallback calls extract_sections
        with patch("analyzer.project_checker.extract_sections", wraps=extract_sections) as spy_pc, \
             patch("analyzer.section_quality.extract_sections", wraps=extract_sections) as spy_sq:
            res_pc = check_project_descriptions(text, resume_sections=None)
            res_sq = analyze_section_quality(text, resume_sections=None)
            self.assertEqual(spy_pc.call_count, 1)
            self.assertEqual(spy_sq.call_count, 1)
            self.assertEqual(res_pc["total_projects"], 1)
            self.assertTrue(res_sq["sections"]["projects"]["present"])

        # {} -> treated as explicitly empty without calling extract_sections
        with patch("analyzer.project_checker.extract_sections", wraps=extract_sections) as spy_pc, \
             patch("analyzer.section_quality.extract_sections", wraps=extract_sections) as spy_sq, \
             patch("analyzer.ats_checker.detect_present_headings") as spy_ats, \
             patch("analyzer.suggestions.detect_present_headings") as spy_sug:
            pc_empty = check_project_descriptions(text, resume_sections={})
            sq_empty = analyze_section_quality(text, resume_sections={})
            ats_empty = analyze_ats(text, [], resume_sections={})
            sug_empty = generate_recommendations(text, resume_sections={})

            self.assertEqual(spy_pc.call_count, 0)
            self.assertEqual(spy_sq.call_count, 0)
            self.assertEqual(spy_ats.call_count, 0)
            self.assertEqual(spy_sug.call_count, 0)
            self.assertEqual(pc_empty["total_projects"], 0)
            self.assertFalse(sq_empty["sections"]["projects"]["present"])
            self.assertEqual(ats_empty["sections_found"], [])
            self.assertEqual(len(sug_empty), 6)  # Contact + 5 missing sections

        # {"projects": ""} -> does not call extract_sections
        with patch("analyzer.project_checker.extract_sections", wraps=extract_sections) as spy_pc:
            pc_blank = check_project_descriptions(text, resume_sections={"projects": ""})
            self.assertEqual(spy_pc.call_count, 0)
            self.assertEqual(pc_blank["total_projects"], 0)


class TestPipelineDataReuse(unittest.TestCase):

    def test_exact_extraction_call_counts_per_pipeline_run(self):
        """Verify exact execution counts for section, skill, and filter helpers."""
        real_mgr = get_skill_dictionary_manager()

        with patch("analyzer.pipeline.extract_sections", wraps=extract_sections) as spy_sections, \
             patch("analyzer.pipeline.extract_skills", wraps=extract_skills) as spy_skills, \
             patch.object(real_mgr, "extract_skills", wraps=real_mgr.extract_skills) as spy_mgr, \
             patch("analyzer.suggestions.filter_skills_in_text", wraps=filter_skills_in_text) as spy_f_sug, \
             patch("analyzer.section_quality.filter_skills_in_text", wraps=filter_skills_in_text) as spy_f_sq, \
             patch("analyzer.project_checker.filter_skills_in_text", wraps=filter_skills_in_text) as spy_f_pc, \
             patch("analyzer.suggestions.extract_skills", wraps=extract_skills) as spy_sugg_skills, \
             patch("analyzer.suggestions._split_sections", wraps=suggestions_mod._split_sections) as spy_split, \
             patch("analyzer.ats_checker.detect_sections", wraps=ats_checker.detect_sections) as spy_ats_sec, \
             patch("analyzer.section_quality.extract_sections", wraps=extract_sections) as spy_sq_sec, \
             patch("analyzer.section_quality.extract_skills", wraps=extract_skills) as spy_sq_skills, \
             patch("analyzer.project_checker.extract_sections", wraps=extract_sections) as spy_pc_sec, \
             patch("analyzer.project_checker.extract_skills", wraps=extract_skills) as spy_pc_skills:

            run_analysis_pipeline(resume_text=SAMPLE_RESUME_A)

            self.assertEqual(spy_sections.call_count, 1)
            self.assertEqual(spy_skills.call_count, 1)
            self.assertEqual(spy_mgr.call_count, 1)
            self.assertEqual(spy_f_sug.call_count, 1)
            self.assertEqual(spy_f_sq.call_count, 2)
            self.assertEqual(spy_f_pc.call_count, 1)
            self.assertEqual(spy_sugg_skills.call_count, 0)
            self.assertEqual(spy_split.call_count, 0)
            self.assertEqual(spy_ats_sec.call_count, 0)
            self.assertEqual(spy_sq_sec.call_count, 0)
            self.assertEqual(spy_sq_skills.call_count, 0)
            self.assertEqual(spy_pc_sec.call_count, 0)
            self.assertEqual(spy_pc_skills.call_count, 0)

    def test_missing_projects_section_does_not_retrigger_extract_sections(self):
        """Resume without a Projects section still runs extract_sections only once."""
        with patch("analyzer.pipeline.extract_sections", wraps=extract_sections) as spy_sections, \
             patch("analyzer.project_checker.extract_sections", wraps=extract_sections) as spy_proj_sections:

            result = run_analysis_pipeline(resume_text=SAMPLE_RESUME_B)

            self.assertEqual(spy_sections.call_count, 1)
            self.assertEqual(spy_proj_sections.call_count, 0)
            self.assertEqual(result["project_analysis"]["total_projects"], 0)

    def test_scoring_receives_precomputed_skills_and_sections_without_rescan(self):
        """calculate_resume_score reuses precomputed skills without re-extracting."""
        scorer_spy = MagicMock(wraps=calculate_resume_score)
        with patch("analyzer.resume_scorer.get_skill_dictionary_manager") as mock_mgr_getter:
            real_mgr = get_skill_dictionary_manager()
            mgr_proxy = MagicMock(wraps=real_mgr)
            mock_mgr_getter.return_value = mgr_proxy

            run_analysis_pipeline(
                resume_text=SAMPLE_RESUME_A,
                hooks={"calculate_resume_score": scorer_spy},
            )

            scorer_spy.assert_called_once()
            _, kwargs = scorer_spy.call_args
            self.assertIn("skills", kwargs)
            self.assertIn("resume_sections", kwargs)
            self.assertIsNotNone(kwargs["skills"])
            self.assertIsNotNone(kwargs["resume_sections"])
            mgr_proxy.extract_skills.assert_not_called()


class TestPipelineIsolation(unittest.TestCase):

    def test_consecutive_requests_get_distinct_contexts_without_leakage(self):
        """Three consecutive runs with varied inputs stay completely isolated."""
        res_a = run_analysis_pipeline(
            resume_text=SAMPLE_RESUME_A,
            job_description="Need Python, Flask, Docker",
            target_role="Backend Developer",
        )
        res_b = run_analysis_pipeline(
            resume_text=SAMPLE_RESUME_B,
            job_description="",
            target_role="Frontend Developer",
        )
        res_c = run_analysis_pipeline(
            resume_text=SAMPLE_RESUME_C,
            job_description="Looking for Tableau and PostgreSQL analyst",
            target_role=None,
        )

        ctx_a, ctx_b, ctx_c = res_a["context"], res_b["context"], res_c["context"]
        self.assertEqual(len({ctx_a.request_id, ctx_b.request_id, ctx_c.request_id}), 3)
        self.assertIsNot(ctx_a, ctx_b)
        self.assertIsNot(ctx_b, ctx_c)

        self.assertIn("Python", ctx_a.skills)
        self.assertNotIn("Python", ctx_b.skills)
        self.assertNotIn("Python", ctx_c.skills)

        self.assertIn("React", ctx_b.skills)
        self.assertNotIn("React", ctx_a.skills)
        self.assertNotIn("React", ctx_c.skills)

        self.assertIn("Tableau", ctx_c.skills)
        self.assertNotIn("Tableau", ctx_a.skills)
        self.assertNotIn("Tableau", ctx_b.skills)

        self.assertEqual(ctx_a.contact_info["email"], "jane.doe@example.com")
        self.assertEqual(ctx_b.contact_info["email"], "alex.smith@example.com")
        self.assertEqual(ctx_c.contact_info["email"], "priya@example.com")

        self.assertTrue(ctx_a.job_match["has_job_description"])
        self.assertFalse(ctx_b.job_match["has_job_description"])
        self.assertTrue(ctx_c.job_match["has_job_description"])

    def test_concurrent_pipeline_executions_are_fully_isolated(self):
        """Concurrent executions via ThreadPoolExecutor produce isolated contexts."""
        work_items = [
            ("A", SAMPLE_RESUME_A, {"Python", "Flask", "Docker"}, "jane.doe@example.com"),
            ("B", SAMPLE_RESUME_B, {"React", "TypeScript"}, "alex.smith@example.com"),
            ("C", SAMPLE_RESUME_C, {"Tableau", "PostgreSQL", "Pandas"}, "priya@example.com"),
            ("A2", SAMPLE_RESUME_A, {"Python", "Flask", "Docker"}, "jane.doe@example.com"),
            ("B2", SAMPLE_RESUME_B, {"React", "TypeScript"}, "alex.smith@example.com"),
            ("C2", SAMPLE_RESUME_C, {"Tableau", "PostgreSQL", "Pandas"}, "priya@example.com"),
        ]

        def _run_one(item):
            label, text, expected_skills, expected_email = item
            res = run_analysis_pipeline(resume_text=text)
            return label, res, expected_skills, expected_email

        with ThreadPoolExecutor(max_workers=6) as executor:
            results = list(executor.map(_run_one, work_items))

        context_ids = set()
        object_ids = set()
        for label, res, expected_skills, expected_email in results:
            ctx = res["context"]
            context_ids.add(ctx.request_id)
            object_ids.add(id(ctx))
            self.assertTrue(expected_skills.issubset(set(ctx.skills)), f"Missing skills in {label}")
            self.assertEqual(ctx.contact_info["email"], expected_email)
            self.assertEqual(set(ctx.skills), set(extract_skills(ctx.resume_text)))
            self.assertEqual(ctx.resume_sections, extract_sections(ctx.resume_text))
            self.assertEqual(ctx.recommendations, generate_recommendations(ctx.resume_text))

        self.assertEqual(len(context_ids), len(work_items))
        self.assertEqual(len(object_ids), len(work_items))

    def test_failed_request_does_not_contaminate_subsequent_request(self):
        """A mid-pipeline failure leaves zero stale state for the next request."""
        with self.assertRaises(RuntimeError):
            run_analysis_pipeline(
                resume_text=SAMPLE_RESUME_A,
                hooks={"analyze_ats": MagicMock(side_effect=RuntimeError("transient failure"))},
            )

        res_b = run_analysis_pipeline(resume_text=SAMPLE_RESUME_B)
        self.assertNotIn("Python", res_b["skills"])
        self.assertEqual(res_b["contact_info"]["email"], "alex.smith@example.com")
        self.assertEqual(res_b["context"].stage_errors, {})


class TestBackwardCompatibility(unittest.TestCase):

    def test_direct_analyzer_calls_match_precomputed_pipeline_calls(self):
        """Direct callers without new optional args return identical results."""
        for text in (SAMPLE_RESUME_A, SAMPLE_RESUME_B, SAMPLE_RESUME_C):
            with self.subTest(first_line=text.splitlines()[0]):
                sections = extract_sections(text)
                skills = extract_skills(text)

                self.assertEqual(
                    calculate_resume_score(text),
                    calculate_resume_score(text, skills=skills, resume_sections=sections),
                )
                self.assertEqual(
                    generate_recommendations(text),
                    generate_recommendations(text, resume_sections=sections, found_skills=skills),
                )
                self.assertEqual(
                    analyze_ats(text, skills),
                    analyze_ats(text, skills, resume_sections=sections),
                )
                self.assertEqual(
                    analyze_section_quality(text, sections),
                    analyze_section_quality(text, sections, skills=skills),
                )
                self.assertEqual(
                    check_project_descriptions(text, sections),
                    check_project_descriptions(text, sections, skills=skills),
                )


class TestFlaskPipelineIntegration(unittest.TestCase):

    def test_app_py_compiles_and_delegates_to_shared_pipeline(self):
        """app.py compiles cleanly and references run_analysis_pipeline in route handler."""
        root = Path(__file__).resolve().parent.parent
        app_path = root / "app.py"
        py_compile.compile(str(app_path), doraise=True)
        source = app_path.read_text(encoding="utf-8")
        self.assertIn("run_analysis_pipeline(", source)

    @unittest.skipUnless(APP_AVAILABLE, "Flask and python-docx are not installed in this environment")
    def test_analyze_and_api_analyze_delegate_to_shared_pipeline_and_cleanup(self):
        """Both /analyze and /api/analyze use run_analysis_pipeline and clean temp files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            orig_folder = flask_app.config["UPLOAD_FOLDER"]
            flask_app.config["UPLOAD_FOLDER"] = tmp_dir
            try:
                client = flask_app.test_client()

                def make_docx():
                    doc = Document()
                    for line in SAMPLE_RESUME_A.splitlines():
                        doc.add_paragraph(line)
                    buf = io.BytesIO()
                    doc.save(buf)
                    return buf.getvalue()

                with patch("app.run_analysis_pipeline", wraps=run_analysis_pipeline) as spy_pipeline:
                    html_resp = client.post(
                        "/analyze",
                        data={"resume": (io.BytesIO(make_docx()), "resume.docx")},
                        content_type="multipart/form-data",
                    )
                    self.assertEqual(html_resp.status_code, 200)
                    self.assertIn(b"Your Resume Analysis", html_resp.data)
                    self.assertEqual(os.listdir(tmp_dir), [])

                    api_resp = client.post(
                        "/api/analyze",
                        data={"resume": (io.BytesIO(make_docx()), "resume.docx")},
                        content_type="multipart/form-data",
                        headers={"Accept": "application/json"},
                    )
                    self.assertEqual(api_resp.status_code, 200)
                    payload = api_resp.get_json()
                    self.assertEqual(payload["status"], "success")
                    self.assertIn("Python", payload["skills"])
                    self.assertEqual(spy_pipeline.call_count, 2)
                    self.assertEqual(os.listdir(tmp_dir), [])
            finally:
                flask_app.config["UPLOAD_FOLDER"] = orig_folder

    @unittest.skipUnless(APP_AVAILABLE, "Flask and python-docx are not installed in this environment")
    def test_pipeline_failure_produces_safe_error_response_and_cleanup(self):
        """Unhandled pipeline errors return safe masked responses and remove temp files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            orig_folder = flask_app.config["UPLOAD_FOLDER"]
            flask_app.config["UPLOAD_FOLDER"] = tmp_dir
            try:
                client = flask_app.test_client()
                doc = Document()
                doc.add_paragraph("Python developer")
                buf = io.BytesIO()
                doc.save(buf)
                docx_bytes = buf.getvalue()

                with patch("app.run_analysis_pipeline", side_effect=RuntimeError("secret internal failure")):
                    api_resp = client.post(
                        "/api/analyze",
                        data={"resume": (io.BytesIO(docx_bytes), "resume.docx")},
                        content_type="multipart/form-data",
                        headers={"Accept": "application/json"},
                    )
                    self.assertEqual(api_resp.status_code, 422)
                    data = api_resp.get_json()
                    self.assertEqual(data["code"], "ANALYSIS_FAILED")
                    self.assertNotIn("secret internal failure", data["error"])
                    self.assertEqual(os.listdir(tmp_dir), [])
            finally:
                flask_app.config["UPLOAD_FOLDER"] = orig_folder


if __name__ == "__main__":
    unittest.main()
