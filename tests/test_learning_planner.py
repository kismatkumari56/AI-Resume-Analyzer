import json
import unittest

from app import app
from analyzer.learning_planner import (
    build_learning_plan,
    export_learning_plan_json,
    export_learning_plan_markdown,
)


class LearningPlannerTests(unittest.TestCase):
    """Unit and route tests for Multi-Week Skill-Gap Learning Planner (Issue #189)."""

    def test_no_missing_skills_returns_empty_safe_plan(self):
        plan = build_learning_plan([], job_description="Python and Flask developer")
        self.assertFalse(plan["has_gaps"])
        self.assertEqual(plan["total_skills"], 0)
        self.assertEqual(plan["total_estimated_hours"], 0)
        self.assertEqual(plan["weeks"], [])

    def test_auto_duration_and_explicit_4_or_8_week_schedules(self):
        small_gaps = ["Docker", "Kubernetes", "PostgreSQL", "AWS"]
        plan_4 = build_learning_plan(small_gaps, job_description="Must have Docker and AWS.", weeks=4)
        self.assertTrue(plan_4["has_gaps"])
        self.assertEqual(plan_4["duration_weeks"], 4)
        self.assertEqual(len(plan_4["weeks"]), 4)
        self.assertGreater(plan_4["total_estimated_hours"], 0)

        large_gaps = ["Python", "Flask", "Docker", "Kubernetes", "AWS", "PostgreSQL", "Redis", "Terraform"]
        auto_8 = build_learning_plan(large_gaps, job_description="Must have Python and Kubernetes.")
        self.assertEqual(auto_8["duration_weeks"], 8)
        self.assertEqual(len(auto_8["weeks"]), 8)
        for wk in auto_8["weeks"]:
            self.assertGreater(wk["estimated_hours"], 0)
            self.assertTrue(wk["checkpoints"])

        with self.assertRaises(ValueError):
            build_learning_plan(small_gaps, weeks=6)

    def test_jd_impact_prioritization_puts_critical_skills_earlier(self):
        jd = """
        Required Qualifications:
        - Must have strong Kubernetes and Docker production experience.
        - Kubernetes cluster operations, Kubernetes monitoring, Kubernetes upgrades.
        Preferred / Nice to have:
        - Experience with Jira or Tailwind CSS is a plus.
        """
        plan = build_learning_plan(
            ["Jira", "Tailwind CSS", "Docker", "Kubernetes"],
            job_description=jd,
            weeks=4,
        )
        ordered = [s["skill"] for s in plan["prioritized_skills"]]
        self.assertEqual(ordered[0], "Kubernetes")
        self.assertIn("Docker", ordered[:2])
        self.assertEqual(plan["prioritized_skills"][0]["impact_tier"], "High")
        self.assertEqual(plan["weeks"][0]["skills"][0]["skill"], "Kubernetes")

    def test_fewer_skills_than_weeks_includes_consolidation_milestones(self):
        plan = build_learning_plan(["Docker", "FastAPI"], weeks=4)
        self.assertEqual(len(plan["weeks"]), 4)
        modes = [wk["mode"] for wk in plan["weeks"]]
        self.assertIn("Skill Acquisition", modes)
        self.assertIn("Consolidation & Practice", modes)
        for wk in plan["weeks"]:
            self.assertTrue(wk["checkpoints"])

    def test_markdown_and_json_exporters(self):
        plan = build_learning_plan(
            ["Docker", "PostgreSQL", "Kubernetes"],
            job_description="Must have Kubernetes and Docker.",
            weeks=4,
        )
        md = export_learning_plan_markdown(plan)
        self.assertIn("# 4-Week Skill-Gap Learning Plan", md)
        self.assertIn("| Priority | Skill |", md)
        self.assertIn("Kubernetes", md)
        self.assertIn("- [ ]", md)

        raw_json = export_learning_plan_json(plan)
        parsed = json.loads(raw_json)
        self.assertEqual(parsed["duration_weeks"], 4)
        self.assertEqual(parsed["total_skills"], 3)

    def test_export_learning_plan_flask_endpoint(self):
        client = app.test_client()
        plan = build_learning_plan(["Docker", "AWS"], weeks=4)
        plan_json = export_learning_plan_json(plan)

        md_resp = client.post(
            "/export-learning-plan",
            data={"plan_json": plan_json, "format": "markdown"},
        )
        self.assertEqual(md_resp.status_code, 200)
        self.assertIn("attachment", md_resp.headers.get("Content-Disposition", ""))
        self.assertIn("# 4-Week Skill-Gap Learning Plan", md_resp.get_data(as_text=True))

        json_resp = client.post(
            "/export-learning-plan",
            data={"plan_json": plan_json, "format": "json"},
        )
        self.assertEqual(json_resp.status_code, 200)
        loaded = json.loads(json_resp.get_data(as_text=True))
        self.assertEqual(loaded["duration_weeks"], 4)

        bad_resp = client.post(
            "/export-learning-plan",
            data={"plan_json": "not-json", "format": "markdown"},
        )
        self.assertEqual(bad_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
