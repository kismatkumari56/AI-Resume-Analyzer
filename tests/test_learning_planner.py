import json
import unittest
from unittest.mock import patch

from app import app
from analyzer.job_matcher import match_resume_to_job
from analyzer.learning_planner import (
    CATEGORY_HOURS,
    build_learning_plan,
    export_learning_plan_json,
    export_learning_plan_markdown,
)
from analyzer.roadmap_generator import generate_roadmap


@patch("analyzer.semantic_matcher.get_embedding_model", return_value=None)
class ChoicePlanningTests(unittest.TestCase):
    def plan(self, skills, jd, weeks=None):
        match = match_resume_to_job(skills, jd)
        return build_learning_plan(
            match["missing_skills"], jd, weeks, requirement_groups=match["requirement_groups"]
        )

    def test_satisfied_choices_schedule_no_work(self, _model):
        for skills, jd in [(["Python"], "Python or Java"),
                           (["Python", "SQL"], "Two of Python, Java, SQL")]:
            with self.subTest(jd=jd):
                plan = self.plan(skills, jd)
                self.assertFalse(plan["has_gaps"])
                self.assertEqual(plan["weeks"], [])
                self.assertEqual(plan["prioritized_skills"], [])
                self.assertEqual(plan["total_estimated_hours"], 0)

    def test_partial_choice_excludes_known_skills_and_uses_category_hours(self, _model):
        jd = "Preferred: Two of JS, JavaScript, Java, SQL"
        plan = self.plan(["JS"], jd, 8)
        item, = plan["prioritized_skills"]
        self.assertEqual(item["level"], "preferred")
        self.assertEqual(item["options"], ["Java", "SQL"])
        self.assertEqual(item["remaining"], 1)
        self.assertEqual(item["estimated_hours"], CATEGORY_HOURS["Databases"])
        self.assertTrue(item["is_minimum_estimate"])
        self.assertEqual(len(plan["weeks"]), 8)
        self.assertEqual([s for w in plan["weeks"] for s in w["skills"]], [item])
        self.assertEqual(sum(w["estimated_hours"] for w in plan["weeks"]),
                         plan["total_estimated_hours"])
        self.assertNotIn("JavaScript", export_learning_plan_markdown(plan))
        self.assertIn("minimum", plan["summary"].lower())

    def test_minimum_estimate_uses_cheapest_distinct_options_after_matches(self, _model):
        jd = "Any 3 of SQL, Java, Docker, Git, Communication"
        hours = {"Databases": 1, "Programming Languages": 19,
                 "Cloud & DevOps": 7, "Soft Skills": 3}
        with patch.dict(CATEGORY_HOURS, hours):
            plan = self.plan(["SQL"], jd)
        item, = plan["prioritized_skills"]
        self.assertEqual(item["options"], ["Java", "Docker", "Git", "Communication"])
        self.assertEqual(item["remaining"], 2)
        self.assertEqual(item["estimated_hours"], 10)
        self.assertEqual(plan["total_skills"], 2)
        self.assertIn("Choose 2 of Java, Docker, Git, Communication", item["action"])
        self.assertIn("minimum", export_learning_plan_markdown(plan).lower())
        self.assertEqual(json.loads(export_learning_plan_json(plan)), plan)

    def test_independent_skill_keeps_its_legacy_estimate(self, _model):
        jd = "Required: SQL and (Python or Java)"
        plan = self.plan(["Python"], jd)
        self.assertEqual(plan, build_learning_plan(["SQL"], jd))
        self.assertEqual(self.plan([], "Required: SQL and Java"),
                         build_learning_plan(["Java", "SQL"], "Required: SQL and Java"))

    def test_gaps_are_structured_even_when_labels_change(self, _model):
        match = match_resume_to_job([], "Required: Git or Docker. Preferred: Java or SQL")
        groups = match["requirement_groups"]
        for group in groups:
            group["gap"] = "Display text"
        with patch("analyzer.jd_parser.parse_job_description", side_effect=AssertionError):
            plan = build_learning_plan(["Display text"], requirement_groups=groups)
        required, preferred = plan["prioritized_skills"]
        self.assertEqual(required["options"], ["Git", "Docker"])
        self.assertEqual(preferred["options"], ["Java", "SQL"])
        self.assertGreater(required["impact_score"], preferred["impact_score"])

    def test_semantic_single_and_unresolved_choice_keep_separate_rules(self, _model):
        rows = [
            {"required_skill": "Docker", "matched_skill": "Kubernetes", "similarity": 85},
            {"required_skill": "Azure", "matched_skill": "AWS", "similarity": 85},
        ]
        jd = "Required: Docker and (Azure or GCP)"
        with patch("analyzer.job_matcher.calculate_semantic_job_match",
                   return_value={"semantically_related_skills": rows}):
            plan = self.plan(["K8s", "AWS"], jd)
        item, = plan["prioritized_skills"]
        self.assertEqual(item["options"], ["Azure", "GCP"])
        self.assertEqual(item["remaining"], 1)

    def test_roadmap_distinguishes_job_choices_from_role_training(self, _model):
        match = match_resume_to_job(["Python"], "Two of Python, Java, SQL")
        gap = {"missing_skills": [{"skill": "Docker", "priority": "High"}]}
        tasks = generate_roadmap(70, job_match=match, skill_gap=gap)["all_tasks"]
        job, = [t for t in tasks if t["category"] == "Job Alignment"]
        self.assertIn("Choose one of Java or SQL", job["description"])
        self.assertNotIn("Python", job["description"])
        self.assertTrue(any("Docker" in task["title"] for task in tasks))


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
