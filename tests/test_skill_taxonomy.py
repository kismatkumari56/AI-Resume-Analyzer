import unittest

from analyzer.job_matcher import extract_job_skills, match_resume_to_job
from analyzer.skill_taxonomy import (
    SKILL_GRAPH,
    are_equivalent,
    expand_related_skills,
    find_domain_matches,
    get_child_skills,
    get_parent_skills,
    get_skill_domain,
    normalize_skill,
)
from analyzer.skills_extractor import SKILLS, extract_skills


class TestSkillTaxonomy(unittest.TestCase):

    def test_every_extractor_skill_exists_in_taxonomy_graph(self):
        for skill in SKILLS:
            self.assertIn(skill, SKILL_GRAPH, f"Missing canonical skill in SKILL_GRAPH: {skill}")

    def test_normalize_skill_aliases_and_variants(self):
        cases = {
            "k8s": "Kubernetes",
            "K8S": "Kubernetes",
            "kube": "Kubernetes",
            "postgres": "PostgreSQL",
            "Postgres": "PostgreSQL",
            "psql": "PostgreSQL",
            "JS": "JavaScript",
            "ecmascript": "JavaScript",
            "ReactJS": "React",
            "react.js": "React",
            "NodeJS": "Node.js",
            "ts": "TypeScript",
            "py": "Python",
            "sklearn": "Scikit-Learn",
            "scikit learn": "Scikit-Learn",
            "cicd": "CI/CD",
            "tf": "TensorFlow",
            "torch": "PyTorch",
            "dsa": "Data Structures",
            "oops": "OOP",
        }
        for variant, expected in cases.items():
            with self.subTest(variant=variant):
                self.assertEqual(normalize_skill(variant), expected)

        # Empty / None / unknown skills handled gracefully
        self.assertEqual(normalize_skill(""), "")
        self.assertEqual(normalize_skill(None), "")
        self.assertEqual(normalize_skill("CustomInternalTool"), "CustomInternalTool")

    def test_are_equivalent_alias_and_hierarchy(self):
        # Exact & alias equivalence
        self.assertTrue(are_equivalent("k8s", "Kubernetes"))
        self.assertTrue(are_equivalent("Postgres", "PostgreSQL"))
        self.assertTrue(are_equivalent("js", "JavaScript"))
        self.assertTrue(are_equivalent("ReactJS", "react.js"))
        self.assertFalse(are_equivalent("Python", "Java"))
        self.assertFalse(are_equivalent("", "Python"))

        # Strict alias equivalence rejects parent-child unless include_parent_child=True
        self.assertFalse(are_equivalent("PyTorch", "Deep Learning", include_parent_child=False))
        self.assertTrue(are_equivalent("PyTorch", "Deep Learning", include_parent_child=True))
        self.assertTrue(are_equivalent("PyTorch", "Machine Learning", include_parent_child=True))
        self.assertTrue(are_equivalent("PostgreSQL", "SQL", include_parent_child=True))
        self.assertTrue(are_equivalent("Flask", "Python", include_parent_child=True))

    def test_parent_child_and_domain_lookups(self):
        self.assertEqual(get_skill_domain("k8s"), "Cloud & DevOps")
        self.assertEqual(get_skill_domain("torch"), "Data Science & AI")
        self.assertIsNone(get_skill_domain("UnknownXYZ"))

        parents = get_parent_skills("PyTorch", recursive=True)
        self.assertIn("Deep Learning", parents)
        self.assertIn("Machine Learning", parents)
        self.assertIn("Artificial Intelligence", parents)
        self.assertIn("Python", parents)

        direct_parents = get_parent_skills("PyTorch", recursive=False)
        self.assertEqual(set(direct_parents), {"Deep Learning", "Python"})

        dl_children = get_child_skills("Deep Learning")
        self.assertIn("PyTorch", dl_children)
        self.assertIn("TensorFlow", dl_children)
        self.assertIn("Keras", dl_children)

    def test_expand_related_skills(self):
        # String or list input, parent expansion
        expanded_torch = expand_related_skills("torch", include_parents=True)
        self.assertEqual(expanded_torch[0], "PyTorch")
        self.assertIn("Deep Learning", expanded_torch)
        self.assertIn("Machine Learning", expanded_torch)
        self.assertIn("Python", expanded_torch)

        # No duplicate items when overlapping hierarchies are supplied
        expanded_multi = expand_related_skills(["PyTorch", "TensorFlow", "k8s"])
        self.assertEqual(len(expanded_multi), len(set(expanded_multi)))
        self.assertIn("Deep Learning", expanded_multi)
        self.assertIn("Docker", expanded_multi)

        # Siblings and children expansion flags
        with_siblings = expand_related_skills(["PostgreSQL"], include_parents=False, include_siblings=True)
        self.assertIn("MySQL", with_siblings)
        with_children = expand_related_skills(["Deep Learning"], include_parents=False, include_children=True)
        self.assertIn("PyTorch", with_children)

        self.assertEqual(expand_related_skills(None), [])
        self.assertEqual(expand_related_skills([]), [])

    def test_find_domain_matches(self):
        matches = find_domain_matches(
            candidate_skills=["PyTorch", "PostgreSQL"],
            required_skills=["Deep Learning", "SQL", "Docker"],
        )
        matched_reqs = {m["required_skill"]: m for m in matches}
        self.assertIn("Deep Learning", matched_reqs)
        self.assertEqual(matched_reqs["Deep Learning"]["matched_skill"], "PyTorch")
        self.assertEqual(matched_reqs["Deep Learning"]["relationship"], "specializes_parent")

        self.assertIn("SQL", matched_reqs)
        self.assertEqual(matched_reqs["SQL"]["matched_skill"], "PostgreSQL")
        self.assertNotIn("Docker", matched_reqs)

    def test_integration_with_skills_extractor_and_job_matcher(self):
        # Standard extract_skills unchanged by default; expand_hierarchy adds domain parents
        text = "Experienced with PyTorch, k8s, and postgres."
        base = extract_skills(text)
        self.assertEqual(base, ["PostgreSQL", "Kubernetes", "PyTorch"])

        expanded = extract_skills(text, expand_hierarchy=True)
        self.assertIn("Deep Learning", expanded)
        self.assertIn("Machine Learning", expanded)
        self.assertIn("SQL", expanded)
        self.assertIn("Docker", expanded)

        # job_matcher normalizes aliases across resume skills & JD and populates domain_related_skills
        jd = "Looking for Deep Learning, Kubernetes, and PostgreSQL engineer. Please attach your CV."
        extracted_jd = extract_job_skills(jd)
        self.assertNotIn("Computer Vision", extracted_jd)  # "CV" false-positive guard

        match = match_resume_to_job(
            resume_skills=["k8s", "postgres", "PyTorch"],
            job_description=jd,
        )
        self.assertIn("Kubernetes", match["matching_skills"])
        self.assertIn("PostgreSQL", match["matching_skills"])
        self.assertTrue(
            any(
                dm["required_skill"] == "Deep Learning" and dm["matched_skill"] == "PyTorch"
                for dm in match["domain_related_skills"]
            )
        )


if __name__ == "__main__":
    unittest.main()
