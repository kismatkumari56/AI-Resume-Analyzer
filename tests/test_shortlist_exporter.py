import csv
import io
import json
import unittest

from pypdf import PdfReader

from analyzer.shortlist_exporter import (
    CSV_COLUMNS,
    export_shortlist,
    export_shortlist_csv,
    export_shortlist_json,
    export_shortlist_pdf,
    rank_candidates,
)
from app import app


CANDIDATES_SAMPLE = [
    {
        "candidate_name": "Rohan Verma",
        "score": 68,
        "ats_result": {"score": 70},
        "job_match": {
            "has_job_description": True,
            "match_percentage": 55,
            "matching_skills": ["Python", "SQL"],
            "missing_skills": ["Flask", "Docker", "Kubernetes"],
        },
    },
    {
        "candidate_name": "Priya Sharma",
        "score": 90,
        "ats_result": {"score": 88},
        "job_match": {
            "has_job_description": True,
            "match_percentage": 92,
            "matching_skills": ["Python", "Flask", "SQL", "Docker"],
            "missing_skills": ["Kubernetes"],
        },
    },
    {
        "candidate_name": "Ananya Iyer",
        "score": 78,
        "ats_result": {"score": 82},
        "job_match": {
            "has_job_description": True,
            "match_percentage": 75,
            "matching_skills": ["Python", "Flask", "SQL"],
            "missing_skills": ["Docker", "Kubernetes"],
        },
    },
]


class TestShortlistExporter(unittest.TestCase):

    def test_empty_and_single_candidate_handling(self):
        empty_res = rank_candidates([], target_role="Backend Engineer")
        self.assertEqual(empty_res["total_candidates"], 0)
        self.assertEqual(empty_res["ranked_candidates"], [])
        self.assertIsNone(empty_res["top_candidate"])
        self.assertEqual(empty_res["average_fit_score"], 0.0)

        single_res = rank_candidates([CANDIDATES_SAMPLE[1]], target_role="Backend Engineer")
        self.assertEqual(single_res["total_candidates"], 1)
        self.assertEqual(single_res["ranked_candidates"][0]["rank"], 1)
        self.assertEqual(single_res["ranked_candidates"][0]["percentile"], 100.0)

    def test_ranking_order_and_comparative_percentiles(self):
        shortlist = rank_candidates(CANDIDATES_SAMPLE, target_role="Senior Backend Engineer")

        self.assertEqual(shortlist["target_role"], "Senior Backend Engineer")
        self.assertEqual(shortlist["total_candidates"], 3)
        ranked = shortlist["ranked_candidates"]

        # Expected order: Priya Sharma > Ananya Iyer > Rohan Verma
        self.assertEqual(
            [c["candidate_name"] for c in ranked],
            ["Priya Sharma", "Ananya Iyer", "Rohan Verma"],
        )
        self.assertEqual([c["rank"] for c in ranked], [1, 2, 3])
        self.assertEqual(ranked[0]["percentile"], 100.0)
        self.assertGreater(ranked[0]["percentile"], ranked[1]["percentile"])
        self.assertGreater(ranked[1]["percentile"], ranked[2]["percentile"])
        self.assertEqual(ranked[0]["shortlist_status"], "Strong Shortlist")

    def test_tie_breaking_logic(self):
        tied = [
            {
                "candidate_name": "Zara Khan",
                "overall_fit_score": 80.0,
                "job_match_score": 80.0,
                "resume_score": 80.0,
                "matching_skills": ["Python", "Flask"],
                "missing_skills": ["Docker", "AWS"],
            },
            {
                "candidate_name": "Meera Nair",
                "overall_fit_score": 80.0,
                "job_match_score": 80.0,
                "resume_score": 80.0,
                "matching_skills": ["Python", "Flask", "SQL"],
                "missing_skills": ["Docker"],  # fewer gaps wins over Zara
            },
            {
                "candidate_name": "Bob Smith",
                "overall_fit_score": 80.0,
                "job_match_score": 80.0,
                "resume_score": 80.0,
                "matching_skills": ["Python", "Flask", "SQL"],
                "missing_skills": ["Docker"],  # same gaps & counts as Meera -> Bob precedes Meera alphabetically
            },
        ]
        ranked = rank_candidates(tied)["ranked_candidates"]
        self.assertEqual(
            [c["candidate_name"] for c in ranked],
            ["Bob Smith", "Meera Nair", "Zara Khan"],
        )
        # All three share identical overall_fit_score -> identical cohort percentile
        self.assertEqual([c["percentile"] for c in ranked], [100.0, 100.0, 100.0])

    def test_csv_json_and_pdf_output_validity(self):
        shortlist = rank_candidates(CANDIDATES_SAMPLE, target_role="Backend Engineer")

        # 1. CSV validity
        csv_text = export_shortlist_csv(shortlist)
        reader = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(len(reader), 3)
        self.assertEqual(list(reader[0].keys()), CSV_COLUMNS)
        self.assertEqual(reader[0]["Rank"], "1")
        self.assertEqual(reader[0]["Candidate Name"], "Priya Sharma")
        self.assertIn("Kubernetes", reader[0]["Skill Gaps"])

        # 2. JSON validity
        json_text = export_shortlist_json(shortlist)
        parsed = json.loads(json_text)
        self.assertEqual(parsed["total_candidates"], 3)
        self.assertEqual(parsed["ranked_candidates"][0]["candidate_name"], "Priya Sharma")

        # 3. PDF validity
        pdf_bytes = export_shortlist_pdf(shortlist)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        pdf_reader = PdfReader(io.BytesIO(pdf_bytes))
        pdf_text = "\n".join(page.extract_text() or "" for page in pdf_reader.pages)
        self.assertIn("Candidate Shortlist & Ranking Report", pdf_text)
        self.assertIn("Priya Sharma", pdf_text)
        self.assertIn("Backend Engineer", pdf_text)

        # Unified export_shortlist errors cleanly on bad format/payload
        with self.assertRaises(ValueError):
            export_shortlist(CANDIDATES_SAMPLE, fmt="xlsx")
        with self.assertRaises(ValueError):
            export_shortlist({"bad": "dict"}, fmt="csv")

    def test_flask_export_shortlist_endpoint(self):
        client = app.test_client()

        for fmt, mime_prefix, ext in [
            ("csv", "text/csv", "csv"),
            ("json", "application/json", "json"),
            ("pdf", "application/pdf", "pdf"),
        ]:
            resp = client.post(
                "/export-shortlist",
                json={
                    "target_role": "Backend Engineer",
                    "format": fmt,
                    "candidates": CANDIDATES_SAMPLE,
                },
            )
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.mimetype.startswith(mime_prefix))
            self.assertIn(f"candidate-shortlist.{ext}", resp.headers["Content-Disposition"])

        bad_resp = client.post(
            "/export-shortlist",
            json={"candidates": CANDIDATES_SAMPLE, "format": "invalid"},
        )
        self.assertEqual(bad_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
