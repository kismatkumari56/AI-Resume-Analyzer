"""Offline unit tests for analyzer.ats_simulator (Issue #133)."""

import unittest

from analyzer.ats_simulator import (
    audit_glyphs_and_ligatures,
    build_ats_preview,
    detect_column_interleaving,
    detect_header_footer_traps,
    simulate_ats_parsing,
)
from analyzer.report_generator import build_report, build_txt_report


class TestATSSimulator(unittest.TestCase):
    def test_clean_single_column_resume_high_fidelity(self):
        blocks = [
            {"page": 1, "x0": 50, "y0": 80, "x1": 560, "y1": 100, "page_width": 612, "page_height": 792, "text": "Jane Doe | jane@example.org | +1 555 234 5678"},
            {"page": 1, "x0": 50, "y0": 130, "x1": 560, "y1": 180, "page_width": 612, "page_height": 792, "text": "EXPERIENCE\nSoftware Engineer at Acme Corp (2022 - Present)"},
            {"page": 1, "x0": 50, "y0": 210, "x1": 560, "y1": 260, "page_width": 612, "page_height": 792, "text": "SKILLS\nPython, Flask, PostgreSQL, Docker"},
        ]
        text = "\n".join(b["text"] for b in blocks)
        result = simulate_ats_parsing(text, pdf_blocks=blocks)

        self.assertEqual(result["fidelity_score"], 100)
        self.assertEqual(result["fidelity_rating"], "Excellent")
        self.assertEqual(result["source_mode"], "provided_blocks")
        self.assertFalse(result["column_interleaving"]["detected"])
        self.assertFalse(result["header_footer_traps"]["detected"])
        self.assertEqual(result["glyph_audit"]["total_issues"], 0)
        self.assertEqual(result["issues"], [])
        self.assertIn("Jane Doe", result["ats_preview"])

    def test_multi_column_interleaving_detected_from_blocks(self):
        blocks = [
            {"page": 1, "x0": 36, "y0": 120, "x1": 260, "y1": 145, "page_width": 612, "page_height": 792, "text": "SKILLS\nPython, SQL"},
            {"page": 1, "x0": 310, "y0": 122, "x1": 570, "y1": 147, "page_width": 612, "page_height": 792, "text": "EXPERIENCE\nBackend Engineer"},
            {"page": 1, "x0": 36, "y0": 160, "x1": 260, "y1": 185, "page_width": 612, "page_height": 792, "text": "EDUCATION\nB.Tech CS"},
            {"page": 1, "x0": 310, "y0": 162, "x1": 570, "y1": 187, "page_width": 612, "page_height": 792, "text": "PROJECTS\nResume Analyzer"},
        ]
        col = detect_column_interleaving(blocks)
        self.assertTrue(col["detected"])
        self.assertEqual(col["method"], "block_coordinates")
        self.assertIn(1, col["pages_affected"])
        self.assertGreaterEqual(col["jump_count"], 2)

        result = simulate_ats_parsing("\n".join(b["text"] for b in blocks), pdf_blocks=blocks)
        self.assertLess(result["fidelity_score"], 90)
        self.assertTrue(any(i["category"] == "column_interleaving" for i in result["issues"]))
        self.assertLess(
            result["engine_profiles"]["legacy_stream"]["score"],
            result["engine_profiles"]["modern_layout_aware"]["score"],
        )

    def test_header_footer_contact_trap_detected(self):
        blocks = [
            {"page": 1, "x0": 50, "y0": 18, "x1": 550, "y1": 40, "page_width": 612, "page_height": 792, "text": "candidate@domain.org | +1 415 555 0199"},
            {"page": 1, "x0": 50, "y0": 120, "x1": 550, "y1": 220, "page_width": 612, "page_height": 792, "text": "EXPERIENCE\nBuilt APIs using Python and Flask."},
            {"page": 1, "x0": 50, "y0": 750, "x1": 550, "y1": 775, "page_width": 612, "page_height": 792, "text": "https://linkedin.com/in/janesmith"},
        ]
        traps = detect_header_footer_traps(blocks)
        self.assertTrue(traps["detected"])
        types = {t["type"] for t in traps["trapped_contacts"]}
        self.assertEqual(types, {"email", "phone", "profile_link"})

        preview, _ = build_ats_preview("", blocks=blocks)
        self.assertIn("[HEADER STRIPPED BY LEGACY ATS]", preview)
        self.assertIn("[FOOTER STRIPPED BY LEGACY ATS]", preview)

    def test_header_contact_duplicated_in_body_is_safe(self):
        blocks = [
            {"page": 1, "x0": 50, "y0": 18, "x1": 550, "y1": 40, "page_width": 612, "page_height": 792, "text": "candidate@domain.org"},
            {"page": 1, "x0": 50, "y0": 120, "x1": 550, "y1": 150, "page_width": 612, "page_height": 792, "text": "Contact: candidate@domain.org"},
        ]
        traps = detect_header_footer_traps(blocks)
        self.assertFalse(traps["detected"])

    def test_docx_header_footer_link_trap_fallback(self):
        extracted_links = {
            "links": [
                {"uri": "mailto:alice@test.org", "category": "email", "source": "docx_header"},
                {"uri": "https://github.com/alice", "category": "github", "source": "docx_footer"},
            ]
        }
        traps = detect_header_footer_traps([], extracted_links=extracted_links)
        self.assertTrue(traps["detected"])
        self.assertEqual(traps["method"], "docx_margin_metadata")
        self.assertEqual(len(traps["trapped_contacts"]), 2)

    def test_ligature_icon_table_and_replacement_audit(self):
        sample = "Deﬁned ﬂowcharts \ue001 ┌──┐ \ufffd for team"
        audit = audit_glyphs_and_ligatures(sample)
        self.assertEqual(audit["ligature_count"], 2)
        self.assertEqual(audit["icon_glyph_count"], 1)
        self.assertEqual(audit["table_artifact_count"], 4)
        self.assertEqual(audit["replacement_char_count"], 1)
        self.assertEqual(audit["severity"], "high")

        preview, _ = build_ats_preview(sample)
        self.assertIn("Defined", preview)
        self.assertIn("flowcharts", preview)
        self.assertIn("[?]", preview)

    def test_text_fallback_detects_columnar_spacing(self):
        text = (
            "SKILLS                  EXPERIENCE\n"
            "Python                  Backend Engineer\n"
            "Docker                  Acme Corporation\n"
            "SQL                     2022 - Present\n"
        )
        result = simulate_ats_parsing(text)
        self.assertEqual(result["source_mode"], "text_fallback")
        self.assertTrue(result["column_interleaving"]["detected"])
        self.assertLess(result["fidelity_score"], 100)

    def test_empty_resume_returns_zero_fidelity(self):
        result = simulate_ats_parsing("")
        self.assertEqual(result["fidelity_score"], 0)
        self.assertEqual(result["fidelity_rating"], "Poor")
        self.assertTrue(any(i["category"] == "empty_text" for i in result["issues"]))

    def test_report_generator_includes_ats_simulation(self):
        sim = simulate_ats_parsing("Deﬁned APIs\nBuilt microservices with Python.")
        data = {
            "score": 80,
            "breakdown": {"Skills": 25},
            "skills": ["Python"],
            "suggestions": [],
            "ats_simulation": sim,
        }
        txt = build_txt_report(data)
        self.assertIn("ATS PARSER FIDELITY SIMULATION", txt)
        self.assertIn(f"{sim['fidelity_score']}/100", txt)
        pdf_bytes = build_report(data)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
