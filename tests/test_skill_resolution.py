import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from analyzer.job_matcher import (
    JOB_SKILLS,
    SKILL_ALIASES,
    canonical_job_skill,
    extract_job_skills,
    match_resume_to_job,
)
from analyzer.keyword_analyzer import analyze_keywords
from analyzer.skill_dictionary import SkillDictionaryManager
from analyzer.skill_gap_analyzer import analyze_skill_gap, normalize_skill_set
from analyzer.skills_extractor import (
    SKILLS,
    extract_skills,
    get_skill_dictionary_manager,
    reload_skills_dictionary,
)


class SkillResolutionTests(unittest.TestCase):
    def assert_shared(self, alias, canonical):
        self.assertEqual(extract_skills(alias), [canonical])
        self.assertEqual(extract_job_skills(alias), [canonical])
        self.assertEqual(canonical_job_skill(alias), canonical)
        result = match_resume_to_job([alias], f"Required: {canonical}")
        self.assertEqual(result["matching_required_skills"], [canonical])
        self.assertEqual(normalize_skill_set([alias, canonical]), {canonical.casefold()})
        keywords = analyze_keywords(f"{alias}, {canonical}")["keywords"]
        self.assertEqual([(k["keyword"], k["count"]) for k in keywords], [(canonical, 2)])

    def test_builtin_aliases_and_overlapping_names(self):
        self.assert_shared("JS", "JavaScript")
        self.assert_shared("PowerBI", "Power BI")
        self.assert_shared("Google Cloud Platform", "GCP")
        self.assert_shared("scikit learn", "Scikit-Learn")

    def test_conflicts_and_invalid_entries(self):
        manager = SkillDictionaryManager(categories={"categories": {
            "First": {"Alpha": ["shared", "Beta", "SHARED", None, 1, {}]},
            "Second": [
                None, {}, {"name": 12}, "  ",
                {"name": "Beta", "aliases": ["shared", "b-two"]},
                {"name": "ALPHA", "aliases": "a-one"},
            ],
        }})
        self.assertEqual(manager.get_categories(), {
            "First": {"Alpha": ["shared", "a-one"]},
            "Second": {"Beta": ["b-two"]},
        })
        self.assertEqual(manager.resolve_skill("B  TWO"), "Beta")
        self.assertEqual(manager.extract_skills("Beta"), ["Beta"])
        self.assertEqual(manager.extract_skills("shared"), ["Alpha"])
        self.assertFalse(manager.add_skill("First", None))
        manager.add_skill("First", "Alpha", ["b-two"])
        self.assertEqual(manager.resolve_skill("b-two"), "Beta")

    def test_runtime_addition_and_file_reload(self):
        manager = get_skill_dictionary_manager()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "skills.json"
            path.write_text(json.dumps({"Custom": {"JavaScript": ["webscript"]}}))
            self.addCleanup(manager.reload)
            with patch.object(manager, "filepath", str(path)):
                reload_skills_dictionary()
                self.assert_shared("webscript", "JavaScript")
                gap = analyze_skill_gap(["webscript"], "Frontend Developer")
                self.assertIn("JavaScript", [item["skill"] for item in gap["matching_skills"]])
                manager.add_skill("Custom", "FluxDB", ["fdb"])
                self.assert_shared("fdb", "FluxDB")
                self.assertIn("FluxDB", JOB_SKILLS)
                self.assertEqual(SKILL_ALIASES["fdb"], "FluxDB")

                path.write_text(json.dumps({"Custom": {"FluxStore": ["webscript"]}}))
                self.assert_shared("webscript", "FluxStore")
                self.assertNotIn("FluxDB", SKILLS)
                self.assertNotIn("fdb", SKILL_ALIASES)
                self.assertEqual(extract_skills("fdb"), [])
                self.assertEqual(extract_job_skills("fdb"), [])
                self.assertEqual(normalize_skill_set(["fdb"]), {"fdb"})
                self.assertFalse(any(k["is_skill"] for k in analyze_keywords("fdb")["keywords"]))

    def test_manual_reload_when_auto_reload_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "skills.json"
            path.write_text('{"Tools": {"First": ["alias"]}}')
            manager = SkillDictionaryManager(filepath=str(path), auto_reload=False)
            path.write_text('{"Tools": {"Second": ["alias"]}}')
            self.assertEqual(manager.resolve_skill("alias"), "First")
            manager.reload()
            self.assertEqual(manager.resolve_skill("alias"), "Second")
