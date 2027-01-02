from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import tempfile
import unittest

from analyzer.cli_runner import (
    SCHEMA_VERSION,
    analyze_batch,
    build_analysis_payload,
    format_as_markdown,
    main,
)

SAMPLE_RESUME = """
Jane Doe
jane@example.com | +1 555-123-4567

Professional Summary
Backend engineer with 3 years of experience building APIs.

Skills
Python, Flask, PostgreSQL, Docker, Git

Work Experience
Software Engineer | Acme Corp | Jan 2021 - Present
- Built REST API services with Python and Flask, reducing latency by 30%.

Education
B.S. Computer Science | State University | 2016 - 2020
"""


class CliRunnerTests(unittest.TestCase):
    """Unit tests for Versioned JSON Analysis Schema & CLI Batch Analyzer (Issue #207)."""

    def test_build_analysis_payload_matches_versioned_schema(self):
        payload = build_analysis_payload(SAMPLE_RESUME, source_path="sample_resume.txt")
        self.assertEqual(payload["schema_version"], SCHEMA_VERSION)
        self.assertIn("generated_at", payload)
        self.assertEqual(payload["source"]["filename"], "sample_resume.txt")
        self.assertGreater(payload["summary"]["overall_score"], 0)
        self.assertIn("ats_score", payload["summary"])
        self.assertIn("Python", [s.title() if s.lower() == "python" else s for s in payload["skills"]])
        self.assertIsInstance(payload["score_breakdown"], dict)
        self.assertIsInstance(payload["ats"], dict)
        self.assertIsInstance(payload["recommendations"], list)
        self.assertIsNone(payload["job_match"])

    def test_cli_matches_extracted_skills_and_shows_them_in_markdown(self):
        text = "Sample Applicant\nSkills\nPython\nProjects\nBuilt reports for a team."
        for jd, expected, missing in [
            ("Python or Java", 100, []),
            ("Python and Java", 50, ["Java"]),
            ("At least two of Python, Java, SQL", 50, ["Java or SQL"]),
        ]:
            with self.subTest(jd=jd):
                payload = build_analysis_payload(text, job_description=jd)
                match = payload["job_match"]
                self.assertEqual(match["matching_skills"], ["Python"])
                self.assertEqual(match["keyword_match_percentage"], expected)
                self.assertEqual(match["missing_skills"], missing)
                report = format_as_markdown(payload)
                self.assertIn("**Matched Skills:** Python", report)
                self.assertIn("**Missing Skills:** " + (", ".join(missing) or "None"), report)

    def test_cli_single_file_json_and_md_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            resume_path = os.path.join(tmpdir, "resume.txt")
            with open(resume_path, "w", encoding="utf-8") as f:
                f.write(SAMPLE_RESUME)

            stdout_json = io.StringIO()
            with redirect_stdout(stdout_json):
                exit_code = main([resume_path, "--format", "json"])
            self.assertEqual(exit_code, 0)
            parsed = json.loads(stdout_json.getvalue())
            self.assertEqual(parsed["schema_version"], SCHEMA_VERSION)
            self.assertEqual(parsed["source"]["filename"], "resume.txt")

            stdout_md = io.StringIO()
            with redirect_stdout(stdout_md):
                exit_code = main([resume_path, "--format", "md"])
            self.assertEqual(exit_code, 0)
            md_text = stdout_md.getvalue()
            self.assertIn("# Resume Analysis: resume.txt", md_text)
            self.assertIn("## Score Breakdown", md_text)
            self.assertIn("## Detected Skills", md_text)

    def test_cli_batch_mode_with_jd_and_output_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            res_dir = os.path.join(tmpdir, "resumes")
            os.makedirs(res_dir)
            for name in ("a.txt", "b.md"):
                with open(os.path.join(res_dir, name), "w", encoding="utf-8") as f:
                    f.write(SAMPLE_RESUME)

            jd_path = os.path.join(tmpdir, "jd.txt")
            with open(jd_path, "w", encoding="utf-8") as f:
                f.write("Looking for Python, Flask, Docker, and Kubernetes.")

            out_path = os.path.join(tmpdir, "report.json")
            exit_code = main([res_dir, "--format", "json", "--jd", jd_path, "--output", out_path])
            self.assertEqual(exit_code, 0)

            with open(out_path, "r", encoding="utf-8") as f:
                batch = json.load(f)
            self.assertEqual(batch["schema_version"], SCHEMA_VERSION)
            self.assertEqual(batch["total_files"], 2)
            self.assertEqual(batch["succeeded"], 2)
            self.assertEqual(batch["failed"], 0)
            self.assertIsNotNone(batch["results"][0]["analysis"]["job_match"])

    def test_error_handling_for_missing_and_unsupported_files(self):
        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            exit_code = main(["nonexistent_resume_12345.pdf", "--format", "json"])
        self.assertEqual(exit_code, 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_file = os.path.join(tmpdir, "resume.xyz")
            with open(bad_file, "w", encoding="utf-8") as f:
                f.write("hello")
            batch = analyze_batch([bad_file])
            self.assertEqual(batch["total_files"], 1)
            self.assertEqual(batch["succeeded"], 0)
            self.assertEqual(batch["failed"], 1)
            self.assertEqual(batch["results"][0]["status"], "error")

    def test_format_as_markdown_handles_minimal_payload(self):
        payload = build_analysis_payload("", source_path=None)
        md = format_as_markdown(payload)
        self.assertIn("# Resume Analysis: Resume", md)
        self.assertIn(SCHEMA_VERSION, md)


if __name__ == "__main__":
    unittest.main()
