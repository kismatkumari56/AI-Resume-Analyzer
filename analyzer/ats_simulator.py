"""Multi-Engine ATS Parser Fidelity & Visual Layout Trap Simulator (Issue #133).

Simulates how legacy stream-based, strict plain-text, and layout-aware
Applicant Tracking Systems (ATS) linearize PDF/text resumes:

1. Column-Order Flattening & Interleaving Detection from PDF block coordinates.
2. Header/Footer Contact Invisibility checks for top/bottom margin regions.
3. Ligature, decorative icon glyph, replacement char, and table-border audits.
4. Deterministic "What ATS Sees" plain-text preview and Parser Fidelity Score.

100% offline and deterministic; uses PyMuPDF (fitz) when available with a
pure-Python text fallback. Zero external API calls.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover - optional runtime fallback
    fitz = None

DISCLAIMER = (
    "This is a deterministic local simulation of common ATS text-extraction "
    "behaviors. Actual parsing varies across commercial ATS vendors."
)

LIGATURE_MAP: Dict[str, str] = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
}

TABLE_ARTIFACT_CHARS = set("┌┐└┘├┤┬┴┼─│═║╔╗╚╝╠╣╦╩╬╒╓╕╖╘╙╛╛╞╟╡╢╤╥╧╨╪╫")
COMMON_SAFE_NON_ASCII = set("•▪●◦■–—‘’“”₹€£¥©®™·…§°±×÷→←")

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
LINK_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com|gitlab\.com)[^\s|,;)]*",
    re.IGNORECASE,
)

HEADER_MARGIN_RATIO = 0.08
FOOTER_MARGIN_RATIO = 0.92
MAX_PREVIEW_CHARS = 2500


def _normalize_block(raw: Any, default_page: int = 1) -> Optional[Dict[str, Any]]:
    """Normalize a PyMuPDF tuple or dict block into a canonical dict."""
    if isinstance(raw, dict):
        text = str(raw.get("text") or "").strip()
        if not text:
            return None
        return {
            "page": int(raw.get("page", default_page)),
            "x0": float(raw.get("x0", 0.0)),
            "y0": float(raw.get("y0", 0.0)),
            "x1": float(raw.get("x1", 0.0)),
            "y1": float(raw.get("y1", 0.0)),
            "page_width": float(raw.get("page_width", 612.0)) or 612.0,
            "page_height": float(raw.get("page_height", 792.0)) or 792.0,
            "text": text,
        }

    if isinstance(raw, (tuple, list)) and len(raw) >= 5:
        text = str(raw[4] or "").strip()
        if not text:
            return None
        return {
            "page": default_page,
            "x0": float(raw[0]),
            "y0": float(raw[1]),
            "x1": float(raw[2]),
            "y1": float(raw[3]),
            "page_width": 612.0,
            "page_height": 792.0,
            "text": text,
        }

    return None


def extract_pdf_layout_blocks(filepath: str) -> List[Dict[str, Any]]:
    """Extract positioned text blocks from a PDF using PyMuPDF if available."""
    if not filepath or fitz is None:
        return []
    if os.path.splitext(filepath)[1].lower() != ".pdf":
        return []
    if not os.path.exists(filepath):
        return []

    blocks: List[Dict[str, Any]] = []
    doc = None
    try:
        doc = fitz.open(filepath)
        for page_idx, page in enumerate(doc, start=1):
            rect = page.rect
            pw = float(rect.width) or 612.0
            ph = float(rect.height) or 792.0
            for raw in page.get_text("blocks"):
                # PyMuPDF block_type == 0 means text block (1 is image)
                if len(raw) >= 7 and raw[6] != 0:
                    continue
                text = str(raw[4] or "").strip()
                if not text:
                    continue
                blocks.append({
                    "page": page_idx,
                    "x0": float(raw[0]),
                    "y0": float(raw[1]),
                    "x1": float(raw[2]),
                    "y1": float(raw[3]),
                    "page_width": pw,
                    "page_height": ph,
                    "text": text,
                })
    except Exception:
        return []
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
    return blocks


def _classify_column(block: Dict[str, Any]) -> str:
    """Classify a block as left, right, or full-width relative to page width."""
    pw = block["page_width"] or 612.0
    x0_ratio = block["x0"] / pw
    x1_ratio = block["x1"] / pw
    width_ratio = max(0.0, x1_ratio - x0_ratio)

    if width_ratio >= 0.62:
        return "full"
    center_ratio = (x0_ratio + x1_ratio) / 2.0
    if center_ratio < 0.48 and x1_ratio <= 0.65:
        return "left"
    if center_ratio >= 0.52 and x0_ratio >= 0.35:
        return "right"
    return "full"


def detect_column_interleaving(
    blocks: Sequence[Dict[str, Any]],
    resume_text: str = "",
) -> Dict[str, Any]:
    """Detect multi-column spatial jumps and potential reading-order scrambling."""
    if blocks:
        by_page: Dict[int, List[Dict[str, Any]]] = {}
        for blk in blocks:
            by_page.setdefault(blk["page"], []).append(blk)

        pages_affected: List[int] = []
        jump_count = 0
        examples: List[str] = []

        for page_num in sorted(by_page):
            page_blocks = by_page[page_num]
            # Sort the way a naive Y-then-X stream flattener reads text
            y_sorted = sorted(page_blocks, key=lambda b: (round(b["y0"] / 6.0), b["x0"]))
            columns = [_classify_column(b) for b in y_sorted]

            left_count = sum(1 for c in columns if c == "left")
            right_count = sum(1 for c in columns if c == "right")
            if left_count == 0 or right_count == 0:
                continue

            page_jumps = 0
            prev_col: Optional[str] = None
            prev_block: Optional[Dict[str, Any]] = None
            for blk, col in zip(y_sorted, columns):
                if col == "full":
                    prev_col = None
                    prev_block = None
                    continue
                if prev_col and col != prev_col:
                    # Check if the two blocks overlap vertically or alternate sharply
                    if prev_block is not None and abs(blk["y0"] - prev_block["y0"]) <= 45.0:
                        page_jumps += 1
                        if len(examples) < 3:
                            left_snip = prev_block["text"].splitlines()[0][:36]
                            right_snip = blk["text"].splitlines()[0][:36]
                            examples.append(
                                f"Page {page_num}: '{left_snip}' <-> '{right_snip}'"
                            )
                prev_col = col
                prev_block = blk

            # Also count column transitions even when slightly staggered
            transitions = 0
            last_lr: Optional[str] = None
            for col in columns:
                if col in ("left", "right"):
                    if last_lr and col != last_lr:
                        transitions += 1
                    last_lr = col

            effective_jumps = max(page_jumps, max(0, transitions - 1) if (left_count >= 2 and right_count >= 2) else 0)
            if effective_jumps > 0:
                pages_affected.append(page_num)
                jump_count += effective_jumps

        detected = jump_count > 0
        severity = "high" if jump_count >= 3 else ("medium" if detected else "none")
        return {
            "detected": detected,
            "pages_affected": pages_affected,
            "jump_count": jump_count,
            "examples": examples,
            "severity": severity,
            "method": "block_coordinates",
        }

    # Pure-text fallback heuristic when PDF block coordinates are unavailable
    lines = [ln for ln in (resume_text or "").splitlines() if ln.strip()]
    wide_gap_lines = [ln for ln in lines if len(re.findall(r"(?: {4,}|\t|\s\|\s)", ln)) >= 1]
    columnar_lines = [
        ln for ln in lines
        if re.search(r"[A-Za-z0-9].{8,}?(?: {4,}|\t)[A-Za-z0-9]", ln)
    ]
    detected = len(columnar_lines) >= 3
    jump_count = len(columnar_lines) if detected else 0
    severity = "medium" if detected else "none"
    examples = [ln.strip()[:72] for ln in columnar_lines[:3]] if detected else []

    return {
        "detected": detected,
        "pages_affected": [1] if detected else [],
        "jump_count": jump_count,
        "examples": examples,
        "severity": severity,
        "method": "text_spacing_heuristic",
        "wide_gap_line_count": len(wide_gap_lines),
    }


def _find_contacts_in_text(text: str) -> Dict[str, List[str]]:
    """Extract normalized email, phone, and profile link matches from text."""
    return {
        "emails": list(dict.fromkeys(m.lower() for m in EMAIL_RE.findall(text or ""))),
        "phones": list(dict.fromkeys(re.sub(r"\s+", " ", m).strip() for m in PHONE_RE.findall(text or ""))),
        "links": list(dict.fromkeys(m.rstrip(".,;:)") for m in LINK_RE.findall(text or ""))),
    }


def detect_header_footer_traps(
    blocks: Sequence[Dict[str, Any]],
    extracted_links: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Warn when contact details appear ONLY in top/bottom page margin zones."""
    if not blocks:
        trapped_links: List[Dict[str, str]] = []
        if extracted_links:
            for rec in extracted_links.get("links", []):
                if rec.get("source") in ("docx_header", "docx_footer") and rec.get("category") in (
                    "email", "phone", "linkedin", "github"
                ):
                    trapped_links.append({
                        "type": rec["category"],
                        "value": rec.get("uri", ""),
                        "zone": "header" if rec["source"] == "docx_header" else "footer",
                    })
        detected = len(trapped_links) > 0
        return {
            "detected": detected,
            "trapped_contacts": trapped_links,
            "header_margin_ratio": HEADER_MARGIN_RATIO,
            "footer_margin_ratio": FOOTER_MARGIN_RATIO,
            "severity": "high" if detected else "none",
            "method": "docx_margin_metadata" if extracted_links else "unavailable",
        }

    margin_text_header: List[str] = []
    margin_text_footer: List[str] = []
    body_text_parts: List[str] = []

    for blk in blocks:
        ph = blk["page_height"] or 792.0
        y_top_ratio = blk["y0"] / ph
        y_bottom_ratio = blk["y1"] / ph
        if y_bottom_ratio <= HEADER_MARGIN_RATIO or y_top_ratio < (HEADER_MARGIN_RATIO * 0.75):
            margin_text_header.append(blk["text"])
        elif y_top_ratio >= FOOTER_MARGIN_RATIO:
            margin_text_footer.append(blk["text"])
        else:
            body_text_parts.append(blk["text"])

    body_contacts = _find_contacts_in_text("\n".join(body_text_parts))
    body_emails = set(body_contacts["emails"])
    body_phones = {re.sub(r"\D", "", p) for p in body_contacts["phones"]}
    body_links = {l.lower() for l in body_contacts["links"]}

    trapped: List[Dict[str, str]] = []
    seen: set = set()

    for zone, parts in (("header", margin_text_header), ("footer", margin_text_footer)):
        if not parts:
            continue
        found = _find_contacts_in_text("\n".join(parts))
        for email in found["emails"]:
            if email not in body_emails and ("email", email) not in seen:
                seen.add(("email", email))
                trapped.append({"type": "email", "value": email, "zone": zone})
        for phone in found["phones"]:
            digits = re.sub(r"\D", "", phone)
            if digits and digits not in body_phones and ("phone", digits) not in seen:
                seen.add(("phone", digits))
                trapped.append({"type": "phone", "value": phone, "zone": zone})
        for link in found["links"]:
            if link.lower() not in body_links and ("link", link.lower()) not in seen:
                seen.add(("link", link.lower()))
                trapped.append({"type": "profile_link", "value": link, "zone": zone})

    detected = len(trapped) > 0
    return {
        "detected": detected,
        "trapped_contacts": trapped,
        "header_margin_ratio": HEADER_MARGIN_RATIO,
        "footer_margin_ratio": FOOTER_MARGIN_RATIO,
        "severity": "high" if detected else "none",
        "method": "pdf_margin_zones",
    }


def audit_glyphs_and_ligatures(text: str) -> Dict[str, Any]:
    """Detect broken PDF ligatures, decorative icon glyphs, replacement chars, and box-drawing borders."""
    text = text or ""
    ligatures: Dict[str, int] = {}
    icon_glyphs: Dict[str, int] = {}
    table_artifacts: Dict[str, int] = {}
    replacement_chars = 0

    for ch in text:
        code = ord(ch)
        if ch in LIGATURE_MAP:
            ligatures[ch] = ligatures.get(ch, 0) + 1
        elif ch == "\ufffd":
            replacement_chars += 1
        elif ch in TABLE_ARTIFACT_CHARS:
            table_artifacts[ch] = table_artifacts.get(ch, 0) + 1
        elif code > 127 and ch not in COMMON_SAFE_NON_ASCII:
            # Private Use Area icons (FontAwesome, Material Icons, Wingdings)
            if 0xE000 <= code <= 0xF8FF:
                icon_glyphs[ch] = icon_glyphs.get(ch, 0) + 1
            # Dingbats, misc symbols, emoji blocks
            elif (
                0x2600 <= code <= 0x27BF
                or 0x1F300 <= code <= 0x1FAFF
                or 0x25A0 <= code <= 0x25FF and ch not in COMMON_SAFE_NON_ASCII
            ):
                icon_glyphs[ch] = icon_glyphs.get(ch, 0) + 1

    ligature_total = sum(ligatures.values())
    icon_total = sum(icon_glyphs.values())
    table_total = sum(table_artifacts.values())
    total_issues = ligature_total + icon_total + table_total + replacement_chars

    if replacement_chars > 0 or total_issues >= 10:
        severity = "high"
    elif total_issues > 0:
        severity = "medium"
    else:
        severity = "none"

    return {
        "ligatures_found": [
            {"char": ch, "normalized": LIGATURE_MAP[ch], "count": count}
            for ch, count in sorted(ligatures.items(), key=lambda kv: (-kv[1], kv[0]))
        ],
        "ligature_count": ligature_total,
        "icon_glyphs_found": [
            {"codepoint": f"U+{ord(ch):04X}", "count": count}
            for ch, count in sorted(icon_glyphs.items(), key=lambda kv: (-kv[1], ord(kv[0])))[:15]
        ],
        "icon_glyph_count": icon_total,
        "table_artifacts": [
            {"char": ch, "count": count}
            for ch, count in sorted(table_artifacts.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
        ],
        "table_artifact_count": table_total,
        "replacement_char_count": replacement_chars,
        "total_issues": total_issues,
        "severity": severity,
    }


def _sanitize_for_ats_preview(text: str) -> str:
    """Apply deterministic plain-text transformations resembling a legacy ATS parser."""
    out_chars: List[str] = []
    for ch in text:
        code = ord(ch)
        if ch in LIGATURE_MAP:
            out_chars.append(LIGATURE_MAP[ch])
        elif ch == "\ufffd":
            out_chars.append("?")
        elif ch in TABLE_ARTIFACT_CHARS:
            out_chars.append(" ")
        elif 0xE000 <= code <= 0xF8FF or 0x2600 <= code <= 0x27BF or 0x1F300 <= code <= 0x1FAFF:
            out_chars.append("[?]")
        else:
            out_chars.append(ch)
    cleaned = "".join(out_chars)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def build_ats_preview(
    resume_text: str,
    blocks: Sequence[Dict[str, Any]] = (),
) -> Tuple[str, bool]:
    """Generate a deterministic 'What ATS Sees' linearized plain-text preview."""
    if blocks:
        lines: List[str] = []
        by_page: Dict[int, List[Dict[str, Any]]] = {}
        for blk in blocks:
            by_page.setdefault(blk["page"], []).append(blk)

        for page_num in sorted(by_page):
            if len(by_page) > 1:
                lines.append(f"--- Page {page_num} ---")
            y_sorted = sorted(by_page[page_num], key=lambda b: (round(b["y0"] / 6.0), b["x0"]))
            for blk in y_sorted:
                ph = blk["page_height"] or 792.0
                if (blk["y1"] / ph) <= HEADER_MARGIN_RATIO:
                    lines.append(f"[HEADER STRIPPED BY LEGACY ATS] {blk['text']}")
                elif (blk["y0"] / ph) >= FOOTER_MARGIN_RATIO:
                    lines.append(f"[FOOTER STRIPPED BY LEGACY ATS] {blk['text']}")
                else:
                    lines.append(blk["text"])
        raw_preview = "\n".join(lines)
    else:
        raw_preview = resume_text or ""

    preview = _sanitize_for_ats_preview(raw_preview)
    if len(preview) > MAX_PREVIEW_CHARS:
        return preview[:MAX_PREVIEW_CHARS].rstrip() + "\n... [preview truncated]", True
    return preview, False


def _score_rating(score: int) -> str:
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 50:
        return "At Risk"
    return "Poor"


def simulate_ats_parsing(
    resume_text: str,
    filepath: Optional[str] = None,
    pdf_blocks: Optional[Sequence[Any]] = None,
    extracted_links: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the multi-engine ATS parser fidelity simulation.

    Args:
        resume_text: Extracted plain text of the resume.
        filepath: Optional path to the uploaded PDF/DOCX for coordinate inspection.
        pdf_blocks: Optional pre-extracted block coordinates (for tests or callers
            that already extracted layout geometry).
        extracted_links: Optional structured link summary from link_extractor.
    """
    text = resume_text or ""
    source_mode = "text_fallback"
    blocks: List[Dict[str, Any]] = []

    if pdf_blocks is not None:
        blocks = [b for b in (_normalize_block(item) for item in pdf_blocks) if b is not None]
        source_mode = "provided_blocks" if blocks else "text_fallback"
    elif filepath:
        blocks = extract_pdf_layout_blocks(filepath)
        if blocks:
            source_mode = "pdf_layout"

    column_interleaving = detect_column_interleaving(blocks, resume_text=text)
    header_footer_traps = detect_header_footer_traps(blocks, extracted_links=extracted_links)
    glyph_audit = audit_glyphs_and_ligatures(text)

    # Combine block text if resume_text was empty
    preview_source = text if text.strip() else "\n".join(b["text"] for b in blocks)
    ats_preview, preview_truncated = build_ats_preview(preview_source, blocks=blocks)

    issues: List[Dict[str, str]] = []
    recommendations: List[str] = []

    # Score deductions (start at 100)
    score = 100

    if column_interleaving["detected"]:
        jumps = column_interleaving["jump_count"]
        penalty = min(30, 12 + jumps * 4) if column_interleaving["method"] == "block_coordinates" else 15
        score -= penalty
        msg = (
            f"Multi-column reading-order interleaving detected ({jumps} spatial jump(s)). "
            "Legacy stream-based ATS parsers may merge unrelated left/right lines."
        )
        rec = "Convert multi-column sections or sidebars into a single-column vertical layout."
        issues.append({
            "category": "column_interleaving",
            "severity": column_interleaving["severity"],
            "message": msg,
            "recommendation": rec,
        })
        recommendations.append(rec)

    if header_footer_traps["detected"]:
        trapped_count = len(header_footer_traps["trapped_contacts"])
        penalty = min(25, 12 + trapped_count * 5)
        score -= penalty
        labels = ", ".join(
            f"{item['type']} ({item['zone']})" for item in header_footer_traps["trapped_contacts"][:4]
        )
        msg = (
            f"Contact details appear only inside page header/footer margins: {labels}. "
            "Many ATS parsers strip margin regions during ingestion."
        )
        rec = "Move your email, phone number, and profile links into the main document body."
        issues.append({
            "category": "header_footer_trap",
            "severity": header_footer_traps["severity"],
            "message": msg,
            "recommendation": rec,
        })
        recommendations.append(rec)

    if glyph_audit["ligature_count"] > 0:
        penalty = min(15, 5 + glyph_audit["ligature_count"] * 2)
        score -= penalty
        found_desc = ", ".join(
            f"'{item['char']}'->{item['normalized']}" for item in glyph_audit["ligatures_found"][:5]
        )
        msg = (
            f"Found {glyph_audit['ligature_count']} typographic ligature character(s) ({found_desc}) "
            "which can break exact keyword matching in older ATS parsers."
        )
        rec = "Export your PDF with standard Unicode text (avoid LaTeX/font ligatures for fi/fl/ff)."
        issues.append({
            "category": "ligatures",
            "severity": "medium",
            "message": msg,
            "recommendation": rec,
        })
        recommendations.append(rec)

    if glyph_audit["icon_glyph_count"] > 0:
        penalty = min(15, 4 + glyph_audit["icon_glyph_count"] * 2)
        score -= penalty
        msg = (
            f"Found {glyph_audit['icon_glyph_count']} decorative icon or Private Use Area glyph(s). "
            "ATS parsers often render these as garbled characters or drop adjacent words."
        )
        rec = "Replace decorative icons (phone/email/bullet emojis) with plain-text labels like 'Email:'."
        issues.append({
            "category": "icon_glyphs",
            "severity": "medium",
            "message": msg,
            "recommendation": rec,
        })
        recommendations.append(rec)

    if glyph_audit["table_artifact_count"] > 0:
        penalty = min(12, 4 + glyph_audit["table_artifact_count"])
        score -= penalty
        msg = (
            f"Detected {glyph_audit['table_artifact_count']} table-border / box-drawing artifact(s) "
            "in extracted text."
        )
        rec = "Avoid decorative ASCII/Unicode box borders and complex nested tables."
        issues.append({
            "category": "table_artifacts",
            "severity": "medium",
            "message": msg,
            "recommendation": rec,
        })
        recommendations.append(rec)

    if glyph_audit["replacement_char_count"] > 0:
        penalty = min(20, 8 + glyph_audit["replacement_char_count"] * 3)
        score -= penalty
        msg = (
            f"Detected {glyph_audit['replacement_char_count']} unreadable replacement character(s) (U+FFFD). "
            "Some font encodings could not be decoded as text."
        )
        rec = "Re-export the resume using a standard embedded font (Arial, Calibri, Helvetica, or Inter)."
        issues.append({
            "category": "encoding_errors",
            "severity": "high",
            "message": msg,
            "recommendation": rec,
        })
        recommendations.append(rec)

    if not preview_source.strip():
        score = 0
        issues.append({
            "category": "empty_text",
            "severity": "high",
            "message": "No readable text could be extracted for ATS simulation.",
            "recommendation": "Upload a text-based PDF or DOCX rather than an image-only scan.",
        })
        recommendations.append("Upload a text-based PDF or DOCX rather than an image-only scan.")

    score = max(0, min(100, int(score)))

    # Multi-engine profile scores
    col_pen = 22 if column_interleaving["detected"] else 0
    hf_pen = 24 if header_footer_traps["detected"] else 0
    glyph_pen = min(25, glyph_audit["ligature_count"] * 3 + glyph_audit["icon_glyph_count"] * 2 + glyph_audit["replacement_char_count"] * 6 + glyph_audit["table_artifact_count"])

    engine_profiles = {
        "legacy_stream": {
            "label": "Legacy Stream Parser",
            "score": max(0, min(100, 100 - col_pen - hf_pen - glyph_pen)) if preview_source.strip() else 0,
            "description": "Naive top-to-bottom PDF stream reader; strips margins and ignores columns.",
        },
        "strict_plain_text": {
            "label": "Strict Plain-Text Filter",
            "score": max(0, min(100, 100 - (col_pen // 2) - hf_pen - min(30, glyph_pen + glyph_audit["ligature_count"] * 2))) if preview_source.strip() else 0,
            "description": "Exact keyword matcher sensitive to ligatures, icons, and font encoding errors.",
        },
        "modern_layout_aware": {
            "label": "Modern Layout-Aware Parser",
            "score": max(0, min(100, 100 - (col_pen // 3) - (hf_pen // 2) - (glyph_pen // 2))) if preview_source.strip() else 0,
            "description": "Bounding-box aware parser that handles some columns and headers better.",
        },
    }

    return {
        "fidelity_score": score,
        "fidelity_rating": _score_rating(score),
        "source_mode": source_mode,
        "engine_profiles": engine_profiles,
        "column_interleaving": column_interleaving,
        "header_footer_traps": header_footer_traps,
        "glyph_audit": glyph_audit,
        "issues": issues,
        "recommendations": list(dict.fromkeys(recommendations)),
        "ats_preview": ats_preview,
        "preview_truncated": preview_truncated,
        "disclaimer": DISCLAIMER,
    }
