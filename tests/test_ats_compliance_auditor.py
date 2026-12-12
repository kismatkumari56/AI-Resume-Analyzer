import io
import os
import tempfile
import unittest
import zipfile

from docx import Document
from fpdf import FPDF

from analyzer.ats_compliance_auditor import (
    SCORING_WEIGHTS,
    audit_ats_compliance,
)
from analyzer.resume_extractor import extract_resume_text
from app import app


def _build_single_column_pdf(path: str) -> None:
    """Create a clean, ATS-compliant single-column PDF resume with right-aligned dates."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=14)
    pdf.text(20, 20, "Priya Sharma")
    pdf.set_font("Helvetica", size=10)
    pdf.text(20, 28, "priya.sharma@example.com | +91 98765 43210 | linkedin.com/in/priya")

    pdf.set_font("Helvetica", style="B", size=12)
    pdf.text(20, 42, "SUMMARY")
    pdf.set_font("Helvetica", size=10)
    pdf.text(20, 49, "Backend software engineer with 3 years of experience building scalable REST APIs in Python.")

    pdf.set_font("Helvetica", style="B", size=12)
    pdf.text(20, 62, "PROFESSIONAL EXPERIENCE")
    pdf.set_font("Helvetica", size=10)
    pdf.text(20, 70, "Software Engineer, Acme Systems")
    pdf.text(145, 70, "Jan 2022 - Present")
    pdf.text(24, 77, "- Engineered high-throughput Flask microservices serving 50,000 daily users.")
    pdf.text(24, 84, "- Optimized PostgreSQL queries, cutting p95 latency by 35%.")

    pdf.set_font("Helvetica", style="B", size=12)
    pdf.text(20, 98, "TECHNICAL SKILLS")
    pdf.set_font("Helvetica", size=10)
    pdf.text(20, 105, "Python, Flask, PostgreSQL, Docker, Git, AWS, Linux, REST API")

    pdf.set_font("Helvetica", style="B", size=12)
    pdf.text(20, 118, "EDUCATION")
    pdf.set_font("Helvetica", size=10)
    pdf.text(20, 125, "B.Tech in Computer Science, National Institute of Technology")
    pdf.text(155, 125, "2018 - 2022")

    pdf.output(path)


def _build_multi_column_pdf(path: str) -> None:
    """Create a 2-column sidebar PDF resume that breaks linear ATS reading order."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)

    # Left sidebar (column 1, drawn top-to-bottom)
    left_lines = [
        "CONTACT",
        "alex@example.com",
        "+1 555-019-2834",
        "github.com/alex",
        "SKILLS",
        "Python",
        "Docker",
        "Kubernetes",
        "React",
        "PostgreSQL",
    ]
    y = 25
    for line in left_lines:
        pdf.text(15, y, line)
        y += 18

    # Right main column (column 2, jumps back up on page!)
    right_lines = [
        "EXPERIENCE",
        "Senior Backend Developer - CloudWorks",
        "Built distributed task queues and deployment pipelines.",
        "Reduced API latency by 40% across microservices.",
        "EDUCATION",
        "B.S. Computer Science - State University (2019)",
        "PROJECTS",
        "Distributed Cache Engine in Go and Redis.",
    ]
    y = 25
    for line in right_lines:
        pdf.text(95, y, line)
        y += 18

    pdf.output(path)


def _build_tabular_pdf(path: str) -> None:
    """Create a PDF resume using explicit table grid cells."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    pdf.text(15, 15, "Jordan Lee | jordan@example.com | +1 555-222-3344")
    pdf.set_y(25)

    with pdf.table() as table:
        rows = [
            ["Section", "Role / Degree", "Dates"],
            ["EXPERIENCE", "Software Developer at Beta Corp", "2021 - 2024"],
            ["SKILLS", "Python, Flask, SQL, Docker, Git", "5+ years"],
            ["EDUCATION", "B.S. Software Engineering", "2017 - 2021"],
        ]
        for row_vals in rows:
            row = table.row()
            for val in row_vals:
                row.cell(val)

    pdf.output(path)


class TestAtsComplianceAuditor(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_documented_scoring_breakdown_sums_to_100(self):
        self.assertEqual(sum(SCORING_WEIGHTS.values()), 100)
        self.assertIn("Layout & Structural Parseability", SCORING_WEIGHTS)
        self.assertIn("Font & Character Encoding", SCORING_WEIGHTS)
        self.assertIn("Header & Contact Info Standardness", SCORING_WEIGHTS)

    def test_standard_single_column_pdf_is_compliant(self):
        pdf_path = os.path.join(self.temp_dir.name, "single_col.pdf")
        _build_single_column_pdf(pdf_path)

        text_before = extract_resume_text(pdf_path)
        audit = audit_ats_compliance(filepath=pdf_path, resume_text=text_before)
        text_after = extract_resume_text(pdf_path)

        # Acceptance Criterion: existing text extraction pipeline untouched
        self.assertEqual(text_before, text_after)

        self.assertEqual(audit["file_format"], "PDF")
        self.assertEqual(audit["layout_type"], "Single-Column")
        self.assertGreaterEqual(audit["overall_score"], 85)
        self.assertEqual(audit["compliance_rating"], "ATS Compliant")
        self.assertEqual(audit["layout_metrics"]["multi_column_pages"], [])
        self.assertEqual(audit["layout_metrics"]["table_count"], 0)
        self.assertIn("Helvetica", audit["fonts_detected"]["standard"])

        total_max = sum(b["max"] for b in audit["breakdown"].values())
        self.assertEqual(total_max, 100)

    def test_multi_column_pdf_is_flagged(self):
        pdf_path = os.path.join(self.temp_dir.name, "multi_col.pdf")
        _build_multi_column_pdf(pdf_path)

        resume_text = extract_resume_text(pdf_path)
        audit = audit_ats_compliance(filepath=pdf_path, resume_text=resume_text)

        self.assertIn("Multi-Column", audit["layout_type"])
        self.assertIn(1, audit["layout_metrics"]["multi_column_pages"])
        elements = [item["element"] for item in audit["problematic_elements"]]
        self.assertTrue(any("Multi-Column" in el for el in elements))
        self.assertLess(
            audit["breakdown"]["Layout & Structural Parseability"]["score"],
            audit["breakdown"]["Layout & Structural Parseability"]["max"],
        )

    def test_tabular_pdf_detects_tables(self):
        pdf_path = os.path.join(self.temp_dir.name, "tabular.pdf")
        _build_tabular_pdf(pdf_path)

        resume_text = extract_resume_text(pdf_path)
        audit = audit_ats_compliance(filepath=pdf_path, resume_text=resume_text)

        self.assertGreater(audit["layout_metrics"]["table_count"], 0)
        elements = [item["element"] for item in audit["problematic_elements"]]
        self.assertTrue(any("Table" in el for el in elements))

    def test_unparseable_characters_and_emojis_detected(self):
        bad_text = (
            "John Doe\n"
            "📧 john@example.com | ☎ +1-555-010-9999\n"
            "EXPERIENCE\n"
            "Built microservices (cid:42) using Python \ufffd and React \ue001.\n"
            "EDUCATION\n"
            "B.Tech Computer Science, 2020 - 2024\n"
            "SKILLS\n"
            "Python, Flask, Docker, SQL, Git, AWS, Linux, Redis"
        )
        audit = audit_ats_compliance(filepath=None, resume_text=bad_text)
        font_block = audit["breakdown"]["Font & Character Encoding"]
        self.assertLess(font_block["score"], font_block["max"])

        defects = audit["fonts_detected"]["char_defects"]
        self.assertGreater(defects["cid_count"], 0)
        self.assertGreater(defects["replacement_count"], 0)
        self.assertGreater(defects["pua_count"], 0)
        self.assertGreater(defects["icon_emoji_count"], 0)

        elements = [item["element"] for item in audit["problematic_elements"]]
        self.assertTrue(any("Encoding" in el or "Unparseable" in el for el in elements))
        self.assertTrue(any("Icons" in el or "Emojis" in el for el in elements))

    def test_unconventional_and_decorated_section_headings(self):
        text = (
            "Jane Doe\n"
            "jane@example.com | 9876543210 | linkedin.com/in/janedoe\n\n"
            "My Journey\n"
            "Worked on full-stack web apps with React and Node.js.\n\n"
            "Toolbox\n"
            "Python, SQL, Git, Docker\n\n"
            "🎓 Education\n"
            "B.Sc Computer Science (2019 - 2023)\n"
        )
        audit = audit_ats_compliance(resume_text=text)
        self.assertIn("My Journey", audit["headers_analysis"]["unconventional_headings"])
        self.assertIn("Toolbox", audit["headers_analysis"]["unconventional_headings"])
        self.assertIn("🎓 Education", audit["headers_analysis"]["decorated_headings"])

        elements = [item["element"] for item in audit["problematic_elements"]]
        self.assertTrue(any("Unconventional Section Headings" in el for el in elements))
        self.assertTrue(any("Decorated Section Headings" in el for el in elements))

    def test_docx_table_and_header_contact_detected(self):
        docx_path = os.path.join(self.temp_dir.name, "table_resume.docx")
        doc = Document()

        # Contact trapped inside DOCX page header
        header_para = doc.sections[0].header.paragraphs[0]
        header_para.text = "hidden.email@example.com | +1 555-333-4444"

        # 2-column layout table
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "SKILLS\nPython, SQL, Docker"
        table.cell(0, 1).text = "EXPERIENCE\nBackend Engineer, 2021 - 2024\nBuilt APIs."
        table.cell(1, 0).text = "EDUCATION\nB.S. CS, 2021"
        table.cell(1, 1).text = "PROJECTS\nCloud Pipeline"
        doc.save(docx_path)

        resume_text = extract_resume_text(docx_path)
        audit = audit_ats_compliance(filepath=docx_path, resume_text=resume_text)

        self.assertEqual(audit["file_format"], "DOCX")
        self.assertGreater(audit["layout_metrics"]["table_count"], 0)
        self.assertTrue(audit["contact_analysis"]["in_header_footer"])
        elements = [item["element"] for item in audit["problematic_elements"]]
        self.assertTrue(any("Table" in el for el in elements))
        self.assertTrue(any("Header/Footer" in el for el in elements))

    def test_docx_floating_textbox_detected(self):
        docx_path = os.path.join(self.temp_dir.name, "textbox_resume.docx")
        doc = Document()
        doc.add_paragraph("John Smith\njohn@example.com | +1 555-123-4567")
        doc.add_paragraph("EXPERIENCE\nEngineer at Acme Corp (2020 - 2024)\nDeveloped services.")
        doc.add_paragraph("EDUCATION\nB.S. CS (2016 - 2020)")
        doc.add_paragraph("SKILLS\nPython, Java, Docker, SQL")
        doc.save(docx_path)

        # Inject a Word floating textbox (<w:txbxContent>) into word/document.xml
        with zipfile.ZipFile(docx_path, "r") as zin:
            items = {name: zin.read(name) for name in zin.namelist()}

        doc_xml = items["word/document.xml"].decode("utf-8")
        textbox_snippet = (
            '<w:p><w:r><w:pict><v:shape xmlns:v="urn:schemas-microsoft-com:vml"><v:textbox>'
            '<w:txbxContent><w:p><w:r><w:t>Floating Box</w:t></w:r></w:p></w:txbxContent>'
            '</v:textbox></v:shape></w:pict></w:r></w:p>'
        )
        doc_xml = doc_xml.replace("</w:body>", textbox_snippet + "</w:body>")
        items["word/document.xml"] = doc_xml.encode("utf-8")

        with zipfile.ZipFile(docx_path, "w") as zout:
            for name, content in items.items():
                zout.writestr(name, content)

        audit = audit_ats_compliance(
            filepath=docx_path,
            resume_text="John Smith\njohn@example.com | +1 555-123-4567\nEXPERIENCE\nEngineer\nEDUCATION\nB.S. CS\nSKILLS\nPython",
        )
        self.assertGreater(audit["layout_metrics"]["text_box_count"], 0)
        elements = [item["element"] for item in audit["problematic_elements"]]
        self.assertTrue(any("Floating Text Boxes" in el for el in elements))

    def test_flask_analyze_route_renders_ats_audit(self):
        pdf_path = os.path.join(self.temp_dir.name, "upload_multi.pdf")
        _build_multi_column_pdf(pdf_path)

        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()

        client = app.test_client()
        response = client.post(
            "/analyze",
            data={"resume": (io.BytesIO(pdf_bytes), "multi_col_resume.pdf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"ATS Structural Compliance Audit", response.data)
        self.assertIn(b"Layout &amp; Structural Parseability", response.data)
        self.assertIn(b"Multi-Column Text Flow", response.data)

    def test_pdf_embedded_image_and_icon_font_detected(self):
        from PIL import Image

        img_path = os.path.join(self.temp_dir.name, "avatar.png")
        Image.new("RGB", (40, 40), color=(100, 120, 200)).save(img_path)

        pdf_path = os.path.join(self.temp_dir.name, "graphic_icon_resume.pdf")
        pdf = FPDF()
        pdf.add_page()
        pdf.image(img_path, x=15, y=15, w=20)
        pdf.set_font("Helvetica", size=11)
        pdf.text(45, 25, "Taylor Ray | taylor@example.com | +1 555-888-7777")
        pdf.set_font("ZapfDingbats", size=11)
        pdf.text(20, 45, "4")
        pdf.set_font("Helvetica", size=11)
        pdf.text(28, 45, "PROFESSIONAL EXPERIENCE: Software Engineer (2022 - Present)")
        pdf.text(20, 60, "EDUCATION: B.S. Computer Science (2018 - 2022)")
        pdf.text(20, 75, "SKILLS: Python, Flask, SQL, Git, Docker, React, Linux, AWS")
        pdf.output(pdf_path)

        resume_text = extract_resume_text(pdf_path)
        audit = audit_ats_compliance(filepath=pdf_path, resume_text=resume_text)

        self.assertGreaterEqual(audit["layout_metrics"]["image_count"], 1)
        self.assertIn("ZapfDingbats", audit["fonts_detected"]["non_standard"])
        elements = [item["element"] for item in audit["problematic_elements"]]
        self.assertTrue(any("Embedded Graphics" in el for el in elements))
        self.assertTrue(any("Non-Standard" in el for el in elements))


if __name__ == "__main__":
    unittest.main()
