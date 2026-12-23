"""Tests for embedded hyperlink extraction, URI security, and pipeline integration."""

import io
import logging
import os
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from fpdf import FPDF
from lxml import etree
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    ArrayObject,
    DictionaryObject,
    NameObject,
    TextStringObject,
)

import app as flask_app
from analyzer.ats_checker import analyze_ats, check_contact
from analyzer.docx_reader import DocxReadError
from analyzer.link_extractor import (
    ALLOWED_SCHEMES,
    build_link_record,
    categorize_link,
    empty_link_summary,
    extract_docx_links,
    extract_pdf_links,
    extract_resume_links,
    validate_and_normalize_uri,
)
from analyzer.resume_extractor import extract_resume_text
from analyzer.resume_scorer import calculate_resume_score
from analyzer.suggestions import generate_recommendations


def _add_docx_hyperlink(paragraph, text: str, url: str) -> None:
    """Append an external <w:hyperlink> element to a python-docx paragraph."""
    part = paragraph.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def _add_docx_internal_bookmark_link(paragraph, text: str, anchor: str) -> None:
    """Append an internal w:anchor <w:hyperlink> (no r:id) to a paragraph."""
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("w:anchor"), anchor)
    run = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def _build_pdf_with_raw_uris(filepath: str, pages_uris: list) -> None:
    """Create a multi-page PDF with raw /Annots -> /A -> /URI dictionaries."""
    base_pdf = FPDF()
    for page_idx, _ in enumerate(pages_uris):
        base_pdf.add_page()
        base_pdf.set_font("Helvetica", size=12)
        base_pdf.cell(0, 10, f"Resume Page {page_idx + 1}")
    raw_bytes = bytes(base_pdf.output())

    reader = PdfReader(io.BytesIO(raw_bytes))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)

    for page_idx, entries in enumerate(pages_uris):
        page = writer.pages[page_idx]
        annots = ArrayObject()
        for entry in entries:
            if isinstance(entry, str):
                action = DictionaryObject(
                    {
                        NameObject("/Type"): NameObject("/Action"),
                        NameObject("/S"): NameObject("/URI"),
                        NameObject("/URI"): TextStringObject(entry),
                    }
                )
            else:
                action = entry
            annot = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Annot"),
                    NameObject("/Subtype"): NameObject("/Link"),
                    NameObject("/Rect"): ArrayObject(),
                    NameObject("/A"): writer._add_object(action),
                }
            )
            annots.append(writer._add_object(annot))
        page[NameObject("/Annots")] = annots

    with open(filepath, "wb") as fh:
        writer.write(fh)


class TestUriValidationAndCategorization(unittest.TestCase):
    def test_allowed_schemes_constant(self):
        self.assertEqual(ALLOWED_SCHEMES, {"http", "https", "mailto", "tel"})

    def test_valid_uris_normalized(self):
        cases = [
            (
                "HTTPS://LinkedIn.com/in/JaneDoe/",
                "https://linkedin.com/in/JaneDoe/",
            ),
            (
                "http://Example.ORG:8080/portfolio?tab=work#top",
                "http://example.org:8080/portfolio?tab=work#top",
            ),
            (
                "MAILTO:Jane.Doe@Example.COM?subject=Hi",
                "mailto:jane.doe@example.com",
            ),
            (
                "mailto:Jane.Doe@Example.COM?subject=Job Application for Role&body=See attached",
                "mailto:jane.doe@example.com",
            ),
            (
                "tel:+1 (555) 123-4567",
                "tel:+15551234567",
            ),
            (
                "http://[::1]:8000/projects",
                "http://[::1]:8000/projects",
            ),
            (
                "https://127.0.0.1/demo",
                "https://127.0.0.1/demo",
            ),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                normalized, is_valid = validate_and_normalize_uri(raw)
                self.assertTrue(is_valid)
                self.assertEqual(normalized, expected)

    def test_rejected_schemes_and_malformed_uris(self):
        rejected_inputs = [
            None,
            "",
            "   ",
            "javascript:alert(1)",
            "JaVaScRiPt:alert('xss')",
            "data:text/html,<script>alert(1)</script>",
            "file:///etc/passwd",
            "ftp://example.com/resume.pdf",
            "/relative/path/to/page",
            "linkedin.com/in/janedoe",
            "https://user:pass@linkedin.com/in/janedoe",
            "https://evil.com@linkedin.com/in/janedoe",
            "https://linkedin.com:99999/in/janedoe",
            "https://linkedin.com:abc/in/janedoe",
            "https://linkedin.com:/in/janedoe",
            "http://[::1/projects",
            "http://[invalid::ipv6]/projects",
            "https://linkedin.com/in/jane doe",
            "https://linkedin.com/in/jane\r\ndoe",
            "https://linkedin.com/in/jane\x00doe",
            "https://linkedin.com/in/jané",
            "mailto:",
            "mailto:not-an-email",
            "mailto:@example.com",
            "mailto:jane@",
            "mailto:jane doe@example.com",
            "mailto:jane doe@example.com?subject=Hi",
            "mailto: jane@example.com",
            "mailto:jane@example.com?subject=Hi\r\nBcc:evil@example.com",
            "mailto:jane@example.com\t?subject=Hi",
            "mailto:jane@example.com?subject=Hi\x00",
            "tel:",
            "tel:abc",
            "tel:12",
            "tel:++12345",
        ]
        for raw in rejected_inputs:
            with self.subTest(raw=raw):
                normalized, is_valid = validate_and_normalize_uri(raw)
                self.assertFalse(is_valid)
                self.assertIsNone(normalized)

    def test_categorization_and_domain_spoofing_protection(self):
        self.assertEqual(categorize_link("mailto:jane@example.com"), "email")
        self.assertEqual(categorize_link("tel:+15551234567"), "phone")
        self.assertEqual(
            categorize_link("https://www.linkedin.com/in/janedoe"), "linkedin"
        )
        self.assertEqual(
            categorize_link("https://github.com/janedoe"), "github"
        )
        self.assertEqual(
            categorize_link("https://janedoe.github.io/portfolio"), "portfolio"
        )
        self.assertEqual(
            categorize_link("https://janedoe.dev"), "portfolio"
        )
        self.assertEqual(
            categorize_link("https://example.org/portfolio"), "portfolio"
        )
        self.assertEqual(
            categorize_link("https://example.org/docs"), "other"
        )
        # Domain spoofing must NOT be misclassified as linkedin/github/portfolio
        self.assertEqual(
            categorize_link("https://evil.com/linkedin.com/in/janedoe"), "other"
        )
        self.assertEqual(
            categorize_link("https://evil.com/github.com/janedoe"), "other"
        )
        self.assertEqual(
            categorize_link("https://notlinkedin.com/in/janedoe"), "other"
        )

    def test_visibility_comparison_with_query_encoding_case_and_boundaries(self):
        # Hostname case difference -> still plain_text
        rec = build_link_record(
            "HTTPS://LinkedIn.com/in/JaneDoe",
            source="docx_body",
            display_text="LinkedIn",
            resume_text="Contact: https://linkedin.com/in/janedoe",
        )
        self.assertEqual(rec["visibility"], "plain_text")

        # Query params & percent encoding preserved for meaningful URL distinction
        rec_with_query = build_link_record(
            "https://example.com/search?q=python%20dev",
            source="docx_body",
            display_text="Search",
            resume_text="Visit https://example.com/search?q=python%20dev today.",
        )
        self.assertEqual(rec_with_query["visibility"], "plain_text")

        rec_diff_query = build_link_record(
            "https://example.com/search?q=java",
            source="docx_body",
            display_text="Search",
            resume_text="Visit https://example.com/search?q=python%20dev today.",
        )
        self.assertEqual(rec_diff_query["visibility"], "embedded_only")

        # Strict URL boundaries: /in/jane must NOT match /in/janedoe in plain text
        rec_prefix = build_link_record(
            "https://linkedin.com/in/jane",
            source="pdf_annotation",
            display_text=None,
            resume_text="Profile: https://linkedin.com/in/janedoe",
        )
        self.assertEqual(rec_prefix["visibility"], "embedded_only")

        # Visible anchor text ("LinkedIn") without raw URL is still embedded_only
        rec_anchor = build_link_record(
            "https://linkedin.com/in/janedoe",
            source="docx_body",
            display_text="LinkedIn",
            resume_text="Jane Doe | LinkedIn | GitHub",
        )
        self.assertEqual(rec_anchor["visibility"], "embedded_only")

    def test_fragment_visibility_classification(self):
        # URL with fragment must NOT match plain URL lacking that fragment
        rec_missing_frag = build_link_record(
            "https://example.com/profile#about",
            source="pdf_annotation",
            display_text=None,
            resume_text="Portfolio: https://example.com/profile",
        )
        self.assertEqual(rec_missing_frag["visibility"], "embedded_only")

        # Exact URL including fragment must match plain_text
        rec_exact_frag = build_link_record(
            "https://example.com/profile#about",
            source="pdf_annotation",
            display_text=None,
            resume_text="Portfolio: https://example.com/profile#about",
        )
        self.assertEqual(rec_exact_frag["visibility"], "plain_text")

        # Fragment boundary: #about must NOT match #about-me
        rec_partial_frag = build_link_record(
            "https://example.com/profile#about",
            source="pdf_annotation",
            display_text=None,
            resume_text="Portfolio: https://example.com/profile#about-me",
        )
        self.assertEqual(rec_partial_frag["visibility"], "embedded_only")

        # Plain URL without fragment must NOT match URL with fragment in text
        rec_plain_only = build_link_record(
            "https://example.com/profile",
            source="pdf_annotation",
            display_text=None,
            resume_text="Portfolio: https://example.com/profile#about",
        )
        self.assertEqual(rec_plain_only["visibility"], "embedded_only")

        # Percent-encoded fragment matches both encoded and decoded plain text
        rec_encoded_frag = build_link_record(
            "https://example.com/profile#my%20section",
            source="docx_body",
            display_text="Profile",
            resume_text="Portfolio: https://example.com/profile#my%20section",
        )
        self.assertEqual(rec_encoded_frag["visibility"], "plain_text")

        rec_decoded_frag = build_link_record(
            "https://example.com/profile#my%20section",
            source="docx_body",
            display_text="Profile",
            resume_text="Portfolio: https://example.com/profile#my section",
        )
        self.assertEqual(rec_decoded_frag["visibility"], "plain_text")

        # Root-slash URLs with fragment/query match both with and without slash
        rec_root_frag_exact = build_link_record(
            "https://example.com/#about",
            source="pdf_annotation",
            display_text=None,
            resume_text="Portfolio: https://example.com/#about",
        )
        self.assertEqual(rec_root_frag_exact["visibility"], "plain_text")

        rec_root_frag_noslash = build_link_record(
            "https://example.com/#about",
            source="pdf_annotation",
            display_text=None,
            resume_text="Portfolio: https://example.com#about",
        )
        self.assertEqual(rec_root_frag_noslash["visibility"], "plain_text")

        rec_root_noslash_to_slash = build_link_record(
            "https://example.com#about",
            source="pdf_annotation",
            display_text=None,
            resume_text="Portfolio: https://example.com/#about",
        )
        self.assertEqual(rec_root_noslash_to_slash["visibility"], "plain_text")

        # Root-slash boundary and missing-fragment checks remain strict
        rec_root_frag_boundary = build_link_record(
            "https://example.com/#about",
            source="pdf_annotation",
            display_text=None,
            resume_text="Portfolio: https://example.com/#about-me",
        )
        self.assertEqual(rec_root_frag_boundary["visibility"], "embedded_only")

        rec_root_frag_missing = build_link_record(
            "https://example.com/#about",
            source="pdf_annotation",
            display_text=None,
            resume_text="Portfolio: https://example.com/",
        )
        self.assertEqual(rec_root_frag_missing["visibility"], "embedded_only")

        # Root-slash query equivalence
        rec_root_query_slash = build_link_record(
            "https://example.com/?tab=work",
            source="pdf_annotation",
            display_text=None,
            resume_text="Portfolio: https://example.com?tab=work",
        )
        self.assertEqual(rec_root_query_slash["visibility"], "plain_text")


class TestPdfLinkExtraction(unittest.TestCase):
    def test_multipage_pdf_annotations_and_dedup_and_goto_skipped(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "resume.pdf")
            goto_action = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Action"),
                    NameObject("/S"): NameObject("/GoTo"),
                    NameObject("/D"): TextStringObject("section-2"),
                }
            )
            _build_pdf_with_raw_uris(
                pdf_path,
                [
                    [
                        "https://linkedin.com/in/janedoe",
                        "mailto:jane@example.com",
                        goto_action,
                    ],
                    [
                        "https://linkedin.com/in/janedoe",  # duplicate across pages
                        "https://github.com/janedoe",
                    ],
                ],
            )

            links = extract_pdf_links(pdf_path, resume_text="Jane Doe\nLinkedIn GitHub Email")
            valid_links = [item for item in links if item["is_valid"]]
            # /GoTo skipped -> 2 links on page 1 + 2 links on page 2 = 4 raw records
            self.assertEqual(len(valid_links), 4)
            for item in valid_links:
                self.assertEqual(item["source"], "pdf_annotation")
                self.assertIsNone(item["display_text"])
                self.assertEqual(item["visibility"], "embedded_only")

            summary = extract_resume_links(pdf_path, resume_text="Jane Doe")
            self.assertEqual(summary["total_count"], 3)
            self.assertEqual(len(summary["links"]), 3)
            self.assertEqual(summary["rejected_count"], 0)
            self.assertEqual(summary["emails"], ["jane@example.com"])
            self.assertEqual(
                summary["linkedin_urls"], ["https://linkedin.com/in/janedoe"]
            )
            self.assertEqual(summary["github_urls"], ["https://github.com/janedoe"])

    def test_annotation_free_and_corrupt_pdf_handling(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plain_pdf = os.path.join(tmpdir, "plain.pdf")
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", size=12)
            pdf.cell(0, 10, "Jane Doe jane@example.com")
            pdf.output(plain_pdf)

            summary = extract_resume_links(plain_pdf, resume_text="Jane Doe jane@example.com")
            self.assertEqual(summary["total_count"], 0)
            self.assertEqual(summary["rejected_count"], 0)
            self.assertFalse(summary["has_embedded_only_links"])

            corrupt_pdf = os.path.join(tmpdir, "corrupt.pdf")
            with open(corrupt_pdf, "wb") as fh:
                fh.write(b"%PDF-1.7\nnot-a-valid-xref-stream")

            with self.assertRaises(Exception):
                extract_resume_links(corrupt_pdf, fail_silently=False)

            silent_summary = extract_resume_links(corrupt_pdf, fail_silently=True)
            self.assertEqual(silent_summary, empty_link_summary())

    def test_indirect_pdf_subtype_and_action_types_and_slash_dedup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "indirect.pdf")
            base_pdf = FPDF()
            base_pdf.add_page()
            base_pdf.set_font("Helvetica", size=12)
            base_pdf.cell(0, 10, "Jane Doe Resume")
            reader = PdfReader(io.BytesIO(bytes(base_pdf.output())))
            writer = PdfWriter()
            writer.add_page(reader.pages[0])

            subtype_ref = writer._add_object(NameObject("/Link"))
            uri_type_ref = writer._add_object(NameObject("/URI"))
            goto_type_ref = writer._add_object(NameObject("/GoTo"))

            annots = ArrayObject(
                [
                    # Valid indirect /Subtype and /S -> /URI (with trailing slash dedup pair)
                    writer._add_object(
                        DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Annot"),
                                NameObject("/Subtype"): subtype_ref,
                                NameObject("/Rect"): ArrayObject(),
                                NameObject("/A"): writer._add_object(
                                    DictionaryObject(
                                        {
                                            NameObject("/S"): uri_type_ref,
                                            NameObject("/URI"): TextStringObject(
                                                "https://linkedin.com/in/janedoe"
                                            ),
                                        }
                                    )
                                ),
                            }
                        )
                    ),
                    writer._add_object(
                        DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Annot"),
                                NameObject("/Subtype"): subtype_ref,
                                NameObject("/Rect"): ArrayObject(),
                                NameObject("/A"): writer._add_object(
                                    DictionaryObject(
                                        {
                                            NameObject("/S"): uri_type_ref,
                                            NameObject("/URI"): TextStringObject(
                                                "https://linkedin.com/in/janedoe/"
                                            ),
                                        }
                                    )
                                ),
                            }
                        )
                    ),
                    # Distinct query and fragment URLs must remain separate
                    writer._add_object(
                        DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Annot"),
                                NameObject("/Subtype"): subtype_ref,
                                NameObject("/Rect"): ArrayObject(),
                                NameObject("/A"): writer._add_object(
                                    DictionaryObject(
                                        {
                                            NameObject("/S"): uri_type_ref,
                                            NameObject("/URI"): TextStringObject(
                                                "https://example.org/docs?tab=a"
                                            ),
                                        }
                                    )
                                ),
                            }
                        )
                    ),
                    writer._add_object(
                        DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Annot"),
                                NameObject("/Subtype"): subtype_ref,
                                NameObject("/Rect"): ArrayObject(),
                                NameObject("/A"): writer._add_object(
                                    DictionaryObject(
                                        {
                                            NameObject("/S"): uri_type_ref,
                                            NameObject("/URI"): TextStringObject(
                                                "https://example.org/docs?tab=b#sec2"
                                            ),
                                        }
                                    )
                                ),
                            }
                        )
                    ),
                    # Indirect non-URI /GoTo action must remain ignored
                    writer._add_object(
                        DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Annot"),
                                NameObject("/Subtype"): subtype_ref,
                                NameObject("/Rect"): ArrayObject(),
                                NameObject("/A"): writer._add_object(
                                    DictionaryObject(
                                        {
                                            NameObject("/S"): goto_type_ref,
                                            NameObject("/D"): TextStringObject("target-1"),
                                        }
                                    )
                                ),
                            }
                        )
                    ),
                ]
            )
            writer.pages[0][NameObject("/Annots")] = annots
            with open(pdf_path, "wb") as fh:
                writer.write(fh)

            summary = extract_resume_links(pdf_path, resume_text="Jane Doe")
            self.assertEqual(summary["total_count"], 3)
            self.assertEqual(
                summary["linkedin_urls"], ["https://linkedin.com/in/janedoe"]
            )
            extracted_uris = [item["uri"] for item in summary["links"]]
            self.assertIn("https://example.org/docs?tab=a", extracted_uris)
            self.assertIn("https://example.org/docs?tab=b#sec2", extracted_uris)
            self.assertEqual(summary["rejected_count"], 0)


class TestDocxLinkExtraction(unittest.TestCase):
    def test_docx_body_tables_merged_cells_headers_footers_and_anchors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            docx_path = os.path.join(tmpdir, "resume.docx")
            doc = Document()
            section = doc.sections[0]
            section.different_first_page_header_footer = True
            doc.settings.odd_and_even_pages_header_footer = True

            # Body paragraph
            p_body = doc.add_paragraph("Jane Doe | ")
            _add_docx_hyperlink(p_body, "LinkedIn", "https://linkedin.com/in/janedoe")
            _add_docx_internal_bookmark_link(p_body, "Jump to Skills", "skills-sec")

            # Table with merged cells sharing identical cell._tc
            table = doc.add_table(rows=1, cols=2)
            cell_0 = table.cell(0, 0)
            cell_1 = table.cell(0, 1)
            cell_0.merge(cell_1)
            p_cell = cell_0.paragraphs[0]
            _add_docx_hyperlink(p_cell, "GitHub", "https://github.com/janedoe")

            # Primary header, footer, first-page header, even-page header
            _add_docx_hyperlink(
                section.header.paragraphs[0], "Email", "mailto:jane@example.com"
            )
            _add_docx_hyperlink(
                section.footer.paragraphs[0], "Portfolio", "https://janedoe.dev"
            )
            _add_docx_hyperlink(
                section.first_page_header.paragraphs[0],
                "Call",
                "tel:+15551234567",
            )
            _add_docx_hyperlink(
                section.even_page_header.paragraphs[0],
                "Blog",
                "https://blog.janedoe.dev",
            )
            _add_docx_hyperlink(
                section.first_page_footer.paragraphs[0],
                "Dribbble",
                "https://dribbble.com/janedoe",
            )
            _add_docx_hyperlink(
                section.even_page_footer.paragraphs[0],
                "Medium",
                "https://medium.com/@janedoe",
            )

            # Section 2 inherits header from section 1 (is_linked_to_previous=True)
            sec2 = doc.add_section()
            self.assertTrue(sec2.header.is_linked_to_previous)

            doc.save(docx_path)

            resume_text = extract_resume_text(docx_path)
            links = extract_docx_links(docx_path, resume_text=resume_text)
            uris = [item["uri"] for item in links if item["is_valid"]]
            self.assertEqual(len(uris), 8)
            self.assertIn("https://linkedin.com/in/janedoe", uris)
            self.assertIn("https://github.com/janedoe", uris)
            self.assertIn("mailto:jane@example.com", uris)
            self.assertIn("https://janedoe.dev", uris)
            self.assertIn("tel:+15551234567", uris)
            self.assertIn("https://blog.janedoe.dev", uris)
            self.assertIn("https://dribbble.com/janedoe", uris)
            self.assertIn("https://medium.com/@janedoe", uris)

            # Check source attribution and display_text
            by_uri = {item["uri"]: item for item in links if item["is_valid"]}
            self.assertEqual(by_uri["https://linkedin.com/in/janedoe"]["source"], "docx_body")
            self.assertEqual(by_uri["https://linkedin.com/in/janedoe"]["display_text"], "LinkedIn")
            self.assertEqual(by_uri["https://github.com/janedoe"]["source"], "docx_table")
            self.assertEqual(by_uri["mailto:jane@example.com"]["source"], "docx_header")
            self.assertEqual(by_uri["https://janedoe.dev"]["source"], "docx_footer")
            self.assertEqual(by_uri["https://dribbble.com/janedoe"]["source"], "docx_footer")
            self.assertEqual(by_uri["https://medium.com/@janedoe"]["source"], "docx_footer")

    def test_docx_content_controls_and_textboxes_with_real_relationships(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            docx_path = os.path.join(tmpdir, "sdt_textbox.docx")
            doc = Document()
            section = doc.sections[0]

            # <w:sdt>/<w:sdtContent> wrapping a paragraph and table in the body
            sdt = OxmlElement("w:sdt")
            sdt_content = OxmlElement("w:sdtContent")
            p_sdt = OxmlElement("w:p")
            r_id_body = doc.part.relate_to(
                "https://linkedin.com/in/sdt-user", RT.HYPERLINK, is_external=True
            )
            hl_sdt = OxmlElement("w:hyperlink")
            hl_sdt.set(qn("r:id"), r_id_body)
            run_sdt = OxmlElement("w:r")
            t_sdt = OxmlElement("w:t")
            t_sdt.text = "SDT LinkedIn"
            run_sdt.append(t_sdt)
            hl_sdt.append(run_sdt)
            p_sdt.append(hl_sdt)
            sdt_content.append(p_sdt)
            sdt.append(sdt_content)
            doc.element.body.append(sdt)

            # <w:txbxContent> inside <mc:AlternateContent> in header (Choice + Fallback)
            header = section.header
            header.is_linked_to_previous = False
            hdr_part = header.part
            r_id_hdr = hdr_part.relate_to(
                "mailto:header-box@example.com", RT.HYPERLINK, is_external=True
            )
            r_id_hdr_bad = hdr_part.relate_to(
                "javascript:alert(1)", RT.HYPERLINK, is_external=True
            )

            def _make_txbx_tree(uri_rid: str, bad_rid: str):
                txbx = OxmlElement("w:txbxContent")
                p_box = OxmlElement("w:p")
                for label, rid in (("Header Email", uri_rid), ("Bad", bad_rid)):
                    hl = OxmlElement("w:hyperlink")
                    hl.set(qn("r:id"), rid)
                    r = OxmlElement("w:r")
                    t = OxmlElement("w:t")
                    t.text = label
                    r.append(t)
                    hl.append(r)
                    p_box.append(hl)
                txbx.append(p_box)
                return txbx

            mc_ns = "http://schemas.openxmlformats.org/markup-compatibility/2006"
            alt = etree.Element(f"{{{mc_ns}}}AlternateContent")
            choice = etree.Element(f"{{{mc_ns}}}Choice")
            choice.append(_make_txbx_tree(r_id_hdr, r_id_hdr_bad))
            fallback = etree.Element(f"{{{mc_ns}}}Fallback")
            fallback.append(_make_txbx_tree(r_id_hdr, r_id_hdr_bad))
            alt.append(choice)
            alt.append(fallback)
            header.paragraphs[0]._p.append(alt)

            # Body textbox using <w:txbxContent> containing a nested table
            r_id_tbl_box = doc.part.relate_to(
                "https://github.com/textbox-user", RT.HYPERLINK, is_external=True
            )
            p_host = doc.add_paragraph("Sidebar:")
            drawing = OxmlElement("w:drawing")
            txbx_body = OxmlElement("w:txbxContent")
            p_box_gh = OxmlElement("w:p")
            hl_box_gh = OxmlElement("w:hyperlink")
            hl_box_gh.set(qn("r:id"), r_id_tbl_box)
            r_box_gh = OxmlElement("w:r")
            t_box_gh = OxmlElement("w:t")
            t_box_gh.text = "Box GitHub"
            r_box_gh.append(t_box_gh)
            hl_box_gh.append(r_box_gh)
            p_box_gh.append(hl_box_gh)
            txbx_body.append(p_box_gh)
            drawing.append(txbx_body)
            p_host._p.append(drawing)

            doc.save(docx_path)

            summary = extract_resume_links(docx_path, resume_text="Jane Doe")
            self.assertEqual(summary["total_count"], 3)
            # Rejected link inside Choice+Fallback must only be counted once because Fallback is skipped
            self.assertEqual(summary["rejected_count"], 1)
            by_uri = {item["uri"]: item for item in summary["links"]}
            self.assertEqual(by_uri["https://linkedin.com/in/sdt-user"]["source"], "docx_body")
            self.assertEqual(by_uri["https://linkedin.com/in/sdt-user"]["display_text"], "SDT LinkedIn")
            self.assertEqual(by_uri["mailto:header-box@example.com"]["source"], "docx_header")
            self.assertEqual(by_uri["mailto:header-box@example.com"]["display_text"], "Header Email")
            self.assertEqual(by_uri["https://github.com/textbox-user"]["source"], "docx_body")
            self.assertEqual(by_uri["https://github.com/textbox-user"]["display_text"], "Box GitHub")

    def test_docx_size_guard_rejects_oversized_archive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bomb_docx = os.path.join(tmpdir, "bomb.docx")
            # Build a zip archive whose uncompressed word/document.xml exceeds 50 MB
            with zipfile.ZipFile(bomb_docx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("word/document.xml", "A" * (51 * 1024 * 1024))

            with self.assertRaises(DocxReadError):
                extract_resume_links(bomb_docx, fail_silently=False)

            silent = extract_resume_links(bomb_docx, fail_silently=True)
            self.assertEqual(silent, empty_link_summary())

    def test_corrupt_docx_handling(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_docx = os.path.join(tmpdir, "bad.docx")
            with open(bad_docx, "wb") as fh:
                fh.write(b"not a zip archive")

            with self.assertRaises(DocxReadError):
                extract_resume_links(bad_docx, fail_silently=False)

            self.assertEqual(
                extract_resume_links(bad_docx, fail_silently=True),
                empty_link_summary(),
            )


class TestSecurityAndZeroLeakage(unittest.TestCase):
    def test_rejected_uris_never_leak_in_outputs_logs_or_http_response(self):
        secret_payload = "javascript:alert('SUPER_SECRET_REJECTED_PAYLOAD_123')"
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "malicious.pdf")
            _build_pdf_with_raw_uris(
                pdf_path,
                [[secret_payload, "https://github.com/safeuser"]],
            )

            with self.assertLogs("analyzer", level=logging.DEBUG) as log_cm:
                logging.getLogger("analyzer.link_extractor").debug("probe")
                summary = extract_resume_links(pdf_path, resume_text="Jane Doe")

            self.assertEqual(summary["total_count"], 1)
            self.assertEqual(summary["rejected_count"], 1)
            self.assertNotIn(secret_payload, str(summary))
            for record in log_cm.output:
                self.assertNotIn(secret_payload, record)
                self.assertNotIn("SUPER_SECRET_REJECTED_PAYLOAD_123", record)

            # Check /api/analyze HTTP response never contains rejected URI text
            fpdf = FPDF()
            fpdf.add_page()
            fpdf.set_font("Helvetica", size=12)
            fpdf.multi_cell(
                0,
                10,
                "Jane Doe\nSoftware Engineer\nExperience: Python, Flask\n"
                "Education: B.S. Computer Science\nProjects: AI Analyzer\nSkills: Python",
            )
            base_bytes = bytes(fpdf.output())
            reader = PdfReader(io.BytesIO(base_bytes))
            writer = PdfWriter()
            writer.add_page(reader.pages[0])
            bad_action = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Action"),
                    NameObject("/S"): NameObject("/URI"),
                    NameObject("/URI"): TextStringObject(secret_payload),
                }
            )
            good_action = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Action"),
                    NameObject("/S"): NameObject("/URI"),
                    NameObject("/URI"): TextStringObject("https://github.com/safeuser"),
                }
            )
            writer.pages[0][NameObject("/Annots")] = ArrayObject(
                [
                    writer._add_object(
                        DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Annot"),
                                NameObject("/Subtype"): NameObject("/Link"),
                                NameObject("/Rect"): ArrayObject(),
                                NameObject("/A"): writer._add_object(bad_action),
                            }
                        )
                    ),
                    writer._add_object(
                        DictionaryObject(
                            {
                                NameObject("/Type"): NameObject("/Annot"),
                                NameObject("/Subtype"): NameObject("/Link"),
                                NameObject("/Rect"): ArrayObject(),
                                NameObject("/A"): writer._add_object(good_action),
                            }
                        )
                    ),
                ]
            )
            buf = io.BytesIO()
            writer.write(buf)
            buf.seek(0)

            client = flask_app.app.test_client()
            resp = client.post(
                "/api/analyze",
                data={
                    "resume": (buf, "resume.pdf"),
                    "job_description": "Python Flask Engineer",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            body_text = resp.get_data(as_text=True)
            self.assertNotIn("SUPER_SECRET_REJECTED_PAYLOAD_123", body_text)
            payload = resp.get_json()
            self.assertEqual(payload["extracted_links"]["rejected_count"], 1)
            self.assertEqual(payload["extracted_links"]["total_count"], 1)


class TestPipelineIntegrationAndBackwardCompatibility(unittest.TestCase):
    def test_downstream_functions_preserve_backward_compatibility(self):
        plain_text_missing_links = "Jane Doe\nLinkedIn GitHub Email\nSkills: Python\nExperience: 2 years"

        # Without extracted_links: legacy behavior preserved
        legacy_contact = check_contact(plain_text_missing_links)
        self.assertFalse(legacy_contact["email"])
        self.assertFalse(legacy_contact["profile_link"])

        legacy_ats = analyze_ats(plain_text_missing_links)
        self.assertFalse(legacy_ats["contact"]["email"])
        self.assertFalse(legacy_ats["contact"]["profile_link"])

        legacy_score = calculate_resume_score(plain_text_missing_links)
        legacy_tips = generate_recommendations(plain_text_missing_links)

        # With embedded extracted_links: contact & email score & tips recognize links
        extracted_links = {
            "links": [
                {
                    "uri": "mailto:jane@example.com",
                    "category": "email",
                    "source": "pdf_annotation",
                    "display_text": None,
                    "visibility": "embedded_only",
                    "is_valid": True,
                },
                {
                    "uri": "https://linkedin.com/in/janedoe",
                    "category": "linkedin",
                    "source": "pdf_annotation",
                    "display_text": None,
                    "visibility": "embedded_only",
                    "is_valid": True,
                },
            ],
            "emails": ["jane@example.com"],
            "linkedin_urls": ["https://linkedin.com/in/janedoe"],
            "github_urls": [],
            "portfolio_urls": [],
            "phone_numbers": [],
            "embedded_only_links": [
                {
                    "uri": "mailto:jane@example.com",
                    "category": "email",
                    "source": "pdf_annotation",
                    "display_text": None,
                    "visibility": "embedded_only",
                    "is_valid": True,
                },
                {
                    "uri": "https://linkedin.com/in/janedoe",
                    "category": "linkedin",
                    "source": "pdf_annotation",
                    "display_text": None,
                    "visibility": "embedded_only",
                    "is_valid": True,
                },
            ],
            "has_embedded_only_links": True,
            "rejected_count": 0,
            "total_count": 2,
        }

        updated_contact = check_contact(
            plain_text_missing_links, extracted_links=extracted_links
        )
        self.assertTrue(updated_contact["email"])
        self.assertTrue(updated_contact["profile_link"])

        updated_ats = analyze_ats(
            plain_text_missing_links, extracted_links=extracted_links
        )
        self.assertTrue(updated_ats["contact"]["email"])
        self.assertTrue(updated_ats["contact"]["profile_link"])
        self.assertTrue(
            any("embedded" in rec.lower() for rec in updated_ats["recommendations"])
        )

        updated_score = calculate_resume_score(
            plain_text_missing_links, extracted_links=extracted_links
        )
        self.assertGreater(
            updated_score["breakdown"]["Contact Information"],
            legacy_score["breakdown"]["Contact Information"],
        )

        updated_tips = generate_recommendations(
            plain_text_missing_links, extracted_links=extracted_links
        )
        contact_block = next(
            (blk for blk in updated_tips if blk["section"] == "Contact"), None
        )
        self.assertIsNotNone(contact_block)
        contact_tip_texts = [t["tip"].lower() for t in contact_block["tips"]]
        # Should not claim email/profile are missing when embedded links exist
        self.assertFalse(
            any("no email address found" in txt for txt in contact_tip_texts)
        )
        self.assertFalse(
            any("add a linkedin or github link" in txt for txt in contact_tip_texts)
        )
        self.assertTrue(
            any("embedded" in txt for txt in contact_tip_texts)
        )
        self.assertGreaterEqual(len(legacy_tips), 1)

    def test_flask_analyze_and_mocked_upload_compatibility(self):
        client = flask_app.app.test_client()

        # Mocked extract_resume_text with non-PDF bytes (matching existing test pattern)
        with patch(
            "app.extract_resume_text",
            return_value="Jane Doe\njane@example.com\nSkills: Python\nExperience: 3 years",
        ):
            resp = client.post(
                "/api/analyze",
                data={
                    "resume": (io.BytesIO(b"not-real-pdf-bytes"), "resume.pdf"),
                    "job_description": "Python Developer",
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(data["extracted_links"], empty_link_summary())

        # Real DOCX upload to /analyze HTML endpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            docx_path = os.path.join(tmpdir, "real.docx")
            doc = Document()
            p = doc.add_paragraph("Jane Doe\nSkills: Python, Flask\nExperience: 3 years\n")
            _add_docx_hyperlink(p, "GitHub", "https://github.com/janedoe")
            doc.save(docx_path)

            with open(docx_path, "rb") as fh:
                resp_html = client.post(
                    "/analyze",
                    data={
                        "resume": (fh, "real.docx"),
                        "job_description": "Python Flask Developer",
                    },
                    content_type="multipart/form-data",
                )
            self.assertEqual(resp_html.status_code, 200)

    def test_end_to_end_real_docx_with_embedded_tel_mailto_and_linkedin(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            docx_path = os.path.join(tmpdir, "embedded_contacts.docx")
            doc = Document()
            p = doc.add_paragraph("Jane Doe | ")
            _add_docx_hyperlink(p, "Email Me", "mailto:jane.doe@example.com?subject=Role Inquiry")
            _add_docx_hyperlink(p, "Call Me", "tel:+1 (555) 123-4567")
            _add_docx_hyperlink(p, "LinkedIn", "https://linkedin.com/in/janedoe")
            _add_docx_hyperlink(p, "LinkedIn Copy", "https://linkedin.com/in/janedoe/")
            doc.add_paragraph("Skills: Python, Flask\nExperience: 3 years built APIs")
            doc.save(docx_path)

            resume_text = extract_resume_text(docx_path)
            extracted = extract_resume_links(docx_path, resume_text=resume_text)
            self.assertEqual(extracted["total_count"], 3)
            self.assertEqual(extracted["emails"], ["jane.doe@example.com"])
            self.assertEqual(extracted["phone_numbers"], ["+15551234567"])
            self.assertEqual(extracted["linkedin_urls"], ["https://linkedin.com/in/janedoe"])

            # Scorer, ATS, and suggestions must agree on extracted tel: + mailto: + LinkedIn
            legacy_score = calculate_resume_score(resume_text)
            self.assertEqual(legacy_score["breakdown"]["Contact Information"], 0)

            updated_score = calculate_resume_score(resume_text, extracted_links=extracted)
            self.assertEqual(updated_score["breakdown"]["Contact Information"], 10)
            self.assertIn(
                "embedded phone link",
                updated_score["category_details"]["Contact Information"]["explanation"],
            )

            ats_res = analyze_ats(resume_text, extracted_links=extracted)
            self.assertTrue(ats_res["contact"]["email"])
            self.assertTrue(ats_res["contact"]["phone"])
            self.assertTrue(ats_res["contact"]["profile_link"])
            self.assertTrue(
                any("embedded hyperlinks" in rec.lower() for rec in ats_res["recommendations"])
            )

            tips = generate_recommendations(resume_text, extracted_links=extracted)
            contact_block = next(b for b in tips if b["section"] == "Contact")
            tip_texts = [t["tip"].lower() for t in contact_block["tips"]]
            self.assertFalse(any("no phone number found" in txt for txt in tip_texts))
            self.assertFalse(any("no email address found" in txt for txt in tip_texts))
            self.assertTrue(any("embedded" in txt for txt in tip_texts))

            # Verify live /api/analyze JSON reflects real extracted links and 10/10 contact score
            client = flask_app.app.test_client()
            with open(docx_path, "rb") as fh:
                resp = client.post(
                    "/api/analyze",
                    data={
                        "resume": (fh, "embedded_contacts.docx"),
                        "job_description": "Python Flask Developer",
                    },
                    content_type="multipart/form-data",
                )
            self.assertEqual(resp.status_code, 200)
            payload = resp.get_json()
            self.assertEqual(payload["extracted_links"]["total_count"], 3)
            self.assertEqual(payload["extracted_links"]["phone_numbers"], ["+15551234567"])
            self.assertEqual(payload["score_breakdown"]["Contact Information"], 10)
            self.assertTrue(payload["ats_result"]["contact"]["phone"])

    def test_other_category_embedded_link_does_not_trigger_contact_advisory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            docx_path = os.path.join(tmpdir, "plain_contacts_other_link.docx")
            doc = Document()
            doc.add_paragraph(
                "Jane Doe\njane@example.com | +1 555-123-4567 | https://linkedin.com/in/janedoe\n"
            )
            p_proj = doc.add_paragraph("Projects: ")
            _add_docx_hyperlink(p_proj, "Architecture Spec", "https://example.org/docs/spec")
            doc.save(docx_path)

            resume_text = extract_resume_text(docx_path)
            extracted = extract_resume_links(docx_path, resume_text=resume_text)
            self.assertEqual(extracted["total_count"], 1)
            self.assertEqual(extracted["links"][0]["category"], "other")
            self.assertTrue(extracted["has_embedded_only_links"])

            ats_res = analyze_ats(resume_text, extracted_links=extracted)
            self.assertFalse(
                any("embedded hyperlinks" in rec.lower() for rec in ats_res["recommendations"])
            )

            tips = generate_recommendations(resume_text, extracted_links=extracted)
            contact_block = next(
                (b for b in tips if b["section"] == "Contact"), None
            )
            if contact_block:
                self.assertFalse(
                    any("embedded" in t["tip"].lower() for t in contact_block["tips"])
                )


if __name__ == "__main__":
    unittest.main()
