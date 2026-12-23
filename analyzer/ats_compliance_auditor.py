"""ATS Parsing Compliance Auditor & Structural Layout Compatibility Checker (Issue #82).

Audits PDF, DOCX, and plain-text resumes for structural compatibility with
legacy Applicant Tracking Systems (e.g., Workday, Taleo, Greenhouse) without
altering the existing text extraction pipeline.

Scoring Breakdown (0-100):
- Layout & Structural Parseability: 40 points max
- Font & Character Encoding: 30 points max
- Header & Contact Info Standardness: 30 points max
"""

import os
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Dict, List, Optional, Set, Tuple

from docx import Document
from pypdf import PdfReader

from analyzer.ats_checker import (
    COMMON_SYMBOLS,
    DATE_RE,
    EMAIL_RE,
    LINK_RE,
    PHONE_RE,
    SECTION_HEADINGS,
)

# Documented scoring weights adding up to 100
SCORING_WEIGHTS = {
    "Layout & Structural Parseability": 40,
    "Font & Character Encoding": 30,
    "Header & Contact Info Standardness": 30,
}

# ATS-safe standard font families (normalized lowercase without spaces/hyphens/style suffixes)
ATS_STANDARD_FONTS = {
    "arial", "arialmt", "calibri", "helvetica", "times", "timesnewroman",
    "timesroman", "georgia", "garamond", "verdana", "tahoma", "cambria",
    "trebuchet", "trebuchetms", "lato", "roboto", "opensans", "inter",
    "segoeui", "liberation", "liberationsans", "liberationserif", "dejavu",
    "dejavusans", "dejavuserif", "courier", "couriernew", "consolas",
    "aptos", "carlito", "nimbus", "nimbussans", "palatino", "bookantiqua",
    "centurygothic", "sourcesanspro", "sourcesans3", "notosans",
}

# Known icon, symbol, or decorative fonts that legacy ATS often fail to parse
NON_STANDARD_FONT_KEYWORDS = {
    "wingdings", "webdings", "zapfdingbats", "dingbats", "symbol",
    "fontawesome", "materialicons", "glyphicons", "icomoon", "ionicons",
    "marlett", "comicsans", "papyrus", "brushscript", "chiller",
    "jokerman", "curlz", "twemoji", "segoeuiemoji", "applesymbols",
    "notoemoji", "fontello", "octicons", "feather",
}

# Standard ATS section headings (expanded with canonical variations)
STANDARD_HEADING_ALIASES = set()
for _group in SECTION_HEADINGS.values():
    STANDARD_HEADING_ALIASES.update(_group)
STANDARD_HEADING_ALIASES.update({
    "publications", "research", "languages", "interests",
    "volunteer experience", "volunteering", "leadership",
    "extracurricular activities", "activities", "honors",
    "relevant coursework", "coursework", "references",
})

# Creative / unconventional headings that confuse legacy ATS parsers
UNCONVENTIONAL_HEADINGS = {
    "my journey", "career journey", "career story", "my story",
    "where i worked", "where ive worked", "where i've worked",
    "who am i", "who i am", "my background", "background story",
    "toolbox", "my toolbox", "tech arsenal", "my arsenal",
    "superpowers", "skills & superpowers", "what i do", "what i bring",
    "stuff i built", "things i built", "creations", "pedigree",
    "academic voyage", "learning journey", "milestones", "brag sheet",
    "kudos", "passions", "life outside work", "beyond work",
    "areas of awesomeness", "bio", "snapshot",
}

CID_PATTERN = re.compile(r"\(cid:\d+\)")
PAGE_NUM_PATTERN = re.compile(r"^(?:page\s*)?\d{1,2}(?:\s*(?:of|/)\s*\d{1,2})?$", re.IGNORECASE)
BULLET_ONLY_PATTERN = re.compile(r"^[•▪●◦■\-*–—|·]+$")
TAIL_METADATA_PATTERN = re.compile(
    r"^(?:(?:gpa|cgpa)\s*:?\s*[\d.]+(?:/[\d.]+)?|[A-Za-z .]+,\s*[A-Z]{2}(?:\s*\d{5})?|remote|hybrid|on-?site)$",
    re.IGNORECASE,
)


def _normalize_font_name(raw_font: str) -> str:
    """Normalize a PDF/DOCX font name by removing subset tags and style suffixes."""
    name = (raw_font or "").strip().lstrip("/")
    if "+" in name:
        # PDF subset prefix e.g. ABCDEE+Calibri-Bold -> Calibri-Bold
        name = name.split("+", 1)[1]
    lower = name.lower()
    for suffix in (
        "-bolditalic", "-boldoblique", "-semibolditalic", "-bold",
        "-italic", "-oblique", "-regular", "-medium", "-light",
        "-semibold", "-extrabold", "-thin", "bold", "italic",
        "regular", "psmt", "mt", "ps",
    ):
        if lower.endswith(suffix) and len(lower) > len(suffix):
            lower = lower[:-len(suffix)]
    return re.sub(r"[^a-z0-9]", "", lower)


def _classify_font(raw_font: str, subtype: str = "") -> str:
    """Return 'non_standard', 'standard', or 'unknown' for a font name."""
    if subtype and subtype.strip("/") == "Type3":
        return "non_standard"
    norm = _normalize_font_name(raw_font)
    if not norm:
        return "unknown"
    if any(kw in norm for kw in NON_STANDARD_FONT_KEYWORDS):
        return "non_standard"
    if norm in ATS_STANDARD_FONTS or any(norm.startswith(std) for std in ATS_STANDARD_FONTS):
        return "standard"
    return "unknown"


def _is_decorative_or_pua_char(ch: str) -> Tuple[bool, str]:
    """Identify unparseable PUA characters, replacement chars, or decorative emojis/icons."""
    code = ord(ch)
    if ch in ("\ufffd", "\x00"):
        return True, "replacement"
    if (0xE000 <= code <= 0xF8FF) or (0xF0000 <= code <= 0xFFFFD) or (0x100000 <= code <= 0x10FFFD):
        return True, "pua"
    if code < 128 or ch in COMMON_SYMBOLS or ch.isalpha():
        return False, ""
    if (0x1F300 <= code <= 0x1FAFF) or (0x2600 <= code <= 0x27BF):
        return True, "icon_emoji"
    return False, ""


def _resolve_obj(obj: Any) -> Any:
    """Safely resolve pypdf IndirectObject if present."""
    if hasattr(obj, "get_object"):
        try:
            return obj.get_object()
        except Exception:
            return obj
    return obj


def _inspect_pdf_structure(filepath: str) -> Optional[Dict[str, Any]]:
    """Inspect PDF binary structure for layout, tables, text boxes, fonts, and graphics.

    Returns None if the file cannot be parsed as a valid PDF (e.g. dummy test bytes).
    """
    try:
        reader = PdfReader(filepath)
        page_count = len(reader.pages)
    except Exception:
        return None

    if page_count == 0:
        return None

    multi_column_pages: List[int] = []
    table_pages: List[int] = []
    textbox_pages: List[int] = []
    total_tables_rects = 0
    total_textboxes = 0
    total_images = 0
    total_column_split_rows = 0
    total_upward_y_jumps = 0
    standard_fonts: Set[str] = set()
    non_standard_fonts: Set[str] = set()
    encoding_warnings: List[str] = []
    extracted_chars = 0

    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            mediabox = page.mediabox
            page_width = float(mediabox.width) if mediabox else 612.0
            page_height = float(mediabox.height) if mediabox else 792.0
        except Exception:
            page_width, page_height = 612.0, 792.0

        # 1. Inspect font resources and encoding metadata
        try:
            embedded, unembedded = page._get_fonts()
            for fname in embedded | unembedded:
                clean_name = str(fname).lstrip("/")
                kind = _classify_font(clean_name)
                if kind == "non_standard":
                    non_standard_fonts.add(clean_name)
                elif kind == "standard":
                    standard_fonts.add(clean_name)
        except Exception:
            pass

        try:
            resources = _resolve_obj(page.get("/Resources"))
            if isinstance(resources, dict):
                font_res = _resolve_obj(resources.get("/Font"))
                if isinstance(font_res, dict):
                    for _, font_ref in font_res.items():
                        font_obj = _resolve_obj(font_ref)
                        if not isinstance(font_obj, dict):
                            continue
                        base_font = str(font_obj.get("/BaseFont", "")).lstrip("/")
                        subtype = str(font_obj.get("/Subtype", ""))
                        encoding = str(font_obj.get("/Encoding", ""))
                        has_to_unicode = "/ToUnicode" in font_obj

                        kind = _classify_font(base_font, subtype=subtype)
                        if kind == "non_standard":
                            non_standard_fonts.add(base_font or "Type3-Font")
                        elif kind == "standard" and base_font:
                            standard_fonts.add(base_font)

                        if subtype == "/Type3":
                            encoding_warnings.append(
                                f"Page {page_idx}: Custom Type3 bitmap font detected ({base_font or 'unnamed'}), which legacy ATS often cannot decode."
                            )
                        elif "Identity" in encoding and not has_to_unicode:
                            encoding_warnings.append(
                                f"Page {page_idx}: Font '{base_font or 'unknown'}' uses Identity encoding without a ToUnicode map."
                            )

                # Inspect Form XObjects (often floating frames/containers)
                xobjects = _resolve_obj(resources.get("/XObject"))
                if isinstance(xobjects, dict):
                    page_forms = 0
                    for _, xobj_ref in xobjects.items():
                        xobj = _resolve_obj(xobj_ref)
                        if isinstance(xobj, dict) and str(xobj.get("/Subtype", "")) == "/Form":
                            page_forms += 1
                    if page_forms >= 2:
                        total_textboxes += page_forms
                        if page_idx not in textbox_pages:
                            textbox_pages.append(page_idx)
        except Exception:
            pass

        # 2. Check FreeText PDF annotations (floating annotation boxes)
        try:
            annots = _resolve_obj(page.get("/Annots"))
            if isinstance(annots, list):
                for annot_ref in annots:
                    annot = _resolve_obj(annot_ref)
                    if isinstance(annot, dict) and str(annot.get("/Subtype", "")) == "/FreeText":
                        total_textboxes += 1
                        if page_idx not in textbox_pages:
                            textbox_pages.append(page_idx)
        except Exception:
            pass

        # 3. Inspect embedded images (pypdf 7+ includes inline images in page.images)
        try:
            img_count = len(getattr(page, "images", []) or [])
            total_images += img_count
        except Exception:
            try:
                resources = _resolve_obj(page.get("/Resources"))
                xobjects = _resolve_obj(resources.get("/XObject")) if isinstance(resources, dict) else None
                if isinstance(xobjects, dict):
                    for _, xobj_ref in xobjects.items():
                        xobj = _resolve_obj(xobj_ref)
                        if isinstance(xobj, dict) and str(xobj.get("/Subtype", "")) == "/Image":
                            total_images += 1
            except Exception:
                pass

        # 4. Extract coordinates and vector path operands for column and table analysis
        chunks: List[Dict[str, Any]] = []
        cell_rects = 0
        horiz_lines = 0
        vert_lines = 0
        last_move: Optional[Tuple[float, float]] = None

        def op_visitor(op: Any, args: List[Any], cm: Any, tm: Any) -> None:
            nonlocal cell_rects, horiz_lines, vert_lines, last_move
            try:
                if op == b"re" and len(args) == 4:
                    w = abs(float(args[2]))
                    h = abs(float(args[3]))
                    # Exclude thin horizontal rules (h < 8) and full-page frames
                    is_full_page = w > page_width * 0.85 and h > page_height * 0.85
                    if 15.0 <= w <= page_width * 0.92 and 8.0 <= h <= 300.0 and not is_full_page:
                        cell_rects += 1
                elif op == b"m" and len(args) >= 2:
                    last_move = (float(args[0]), float(args[1]))
                elif op == b"l" and len(args) >= 2 and last_move is not None:
                    nx, ny = float(args[0]), float(args[1])
                    dx = abs(nx - last_move[0])
                    dy = abs(ny - last_move[1])
                    if dy < 1.5 and dx >= 25.0:
                        horiz_lines += 1
                    elif dx < 1.5 and dy >= 15.0:
                        vert_lines += 1
                    last_move = (nx, ny)
            except Exception:
                pass

        def text_visitor(text: str, cm: Any, tm: Any, font_dict: Any, font_size: float) -> None:
            nonlocal extracted_chars
            if not text or not text.strip():
                return
            cleaned = text.strip()
            extracted_chars += len(cleaned)
            try:
                tx, ty = float(tm[4]), float(tm[5])
                x = tx * float(cm[0]) + ty * float(cm[2]) + float(cm[4])
                y = tx * float(cm[1]) + ty * float(cm[3]) + float(cm[5])
            except Exception:
                x, y = 0.0, 0.0

            if font_dict and isinstance(font_dict, dict):
                bf = str(font_dict.get("/BaseFont", "")).lstrip("/")
                if bf:
                    k = _classify_font(bf, str(font_dict.get("/Subtype", "")))
                    if k == "non_standard":
                        non_standard_fonts.add(bf)
                    elif k == "standard":
                        standard_fonts.add(bf)

            if BULLET_ONLY_PATTERN.match(cleaned) or PAGE_NUM_PATTERN.match(cleaned):
                return

            eff_size = font_size if (font_size and 4.0 <= font_size <= 48.0) else 10.5
            chunks.append({"text": cleaned, "x": x, "y": y, "size": eff_size})

        try:
            page.extract_text(visitor_operand_before=op_visitor, visitor_text=text_visitor)
        except Exception:
            try:
                page_txt = page.extract_text() or ""
                extracted_chars += len(page_txt.strip())
            except Exception:
                pass

        # Analyze upward reading-order jumps on the page
        page_y_jumps = 0
        prev_y: Optional[float] = None
        for ch in chunks:
            if len(ch["text"]) < 3:
                continue
            if prev_y is not None and (ch["y"] - prev_y) > max(70.0, page_height * 0.09):
                page_y_jumps += 1
            prev_y = ch["y"]
        total_upward_y_jumps += page_y_jumps

        # Analyze horizontal bands (same y-coordinate) for side-by-side columns
        rows: List[List[Dict[str, Any]]] = []
        for ch in sorted(chunks, key=lambda item: -item["y"]):
            placed = False
            for row in rows:
                if abs(row[0]["y"] - ch["y"]) <= 4.0:
                    row.append(ch)
                    placed = True
                    break
            if not placed:
                rows.append([ch])

        page_split_rows = 0
        for row in rows:
            if len(row) < 2:
                continue
            row_sorted = sorted(row, key=lambda item: item["x"])
            for i in range(len(row_sorted) - 1):
                left = row_sorted[i]
                right = row_sorted[i + 1]
                char_w = max(4.2, left["size"] * 0.45)
                est_left_end = left["x"] + len(left["text"]) * char_w
                gap = right["x"] - est_left_end
                x_dist = right["x"] - left["x"]

                if gap >= 45.0 and x_dist >= 90.0:
                    r_txt = right["text"]
                    # Allow single-column right-aligned dates / locations / GPAs
                    is_right_metadata = (
                        len(r_txt) <= 28
                        and (bool(DATE_RE.search(r_txt)) or bool(TAIL_METADATA_PATTERN.match(r_txt)))
                    )
                    if not is_right_metadata:
                        page_split_rows += 1
                        break

        total_column_split_rows += page_split_rows

        if page_split_rows >= 3 or page_y_jumps >= 1:
            multi_column_pages.append(page_idx)

        if cell_rects >= 4 or (horiz_lines >= 2 and vert_lines >= 2 and page_split_rows >= 2):
            total_tables_rects += max(1, cell_rects // 4)
            table_pages.append(page_idx)

    return {
        "format": "PDF",
        "page_count": page_count,
        "extracted_chars": extracted_chars,
        "multi_column_pages": multi_column_pages,
        "table_pages": table_pages,
        "table_count": total_tables_rects,
        "textbox_pages": textbox_pages,
        "text_box_count": total_textboxes,
        "image_count": total_images,
        "column_split_rows": total_column_split_rows,
        "upward_y_jumps": total_upward_y_jumps,
        "standard_fonts": sorted(standard_fonts),
        "non_standard_fonts": sorted(non_standard_fonts),
        "encoding_warnings": list(dict.fromkeys(encoding_warnings)),
        "contact_in_header_footer": False,
    }


def _inspect_docx_structure(filepath: str) -> Optional[Dict[str, Any]]:
    """Inspect DOCX XML and object structure for tables, text boxes, columns, fonts, and headers."""
    try:
        if not zipfile.is_zipfile(filepath):
            return None
        document = Document(filepath)
    except Exception:
        return None

    table_count = len(document.tables)
    multi_column_sections = 0
    text_box_count = 0
    image_count = 0
    standard_fonts: Set[str] = set()
    non_standard_fonts: Set[str] = set()

    try:
        with zipfile.ZipFile(filepath) as archive:
            xml_names = [
                name for name in archive.namelist()
                if name == "word/document.xml"
                or name == "word/styles.xml"
                or name.startswith("word/header")
                or name.startswith("word/footer")
            ]
            for name in xml_names:
                try:
                    raw_xml = archive.read(name)
                    root = ET.fromstring(raw_xml)
                except Exception:
                    continue
                for elem in root.iter():
                    tag = elem.tag.split("}")[-1]
                    if name != "word/styles.xml":
                        if tag in ("txbxContent", "textbox", "framePr"):
                            text_box_count += 1
                        elif tag in ("blip", "imagedata"):
                            image_count += 1
                        elif tag == "cols":
                            for attr_k, attr_v in elem.attrib.items():
                                if attr_k.split("}")[-1] == "num":
                                    try:
                                        if int(attr_v) > 1:
                                            multi_column_sections += 1
                                    except ValueError:
                                        pass
                    if tag == "rFonts":
                        for attr_k, attr_v in elem.attrib.items():
                            local_k = attr_k.split("}")[-1]
                            if local_k in ("ascii", "hAnsi", "cs") and attr_v:
                                kind = _classify_font(attr_v)
                                if kind == "non_standard":
                                    non_standard_fonts.add(attr_v)
                                elif kind == "standard":
                                    standard_fonts.add(attr_v)
    except Exception:
        pass

    body_text = "\n".join(p.text for p in document.paragraphs if p.text)
    for tbl in document.tables:
        for row in tbl.rows:
            for cell in row.cells:
                body_text += "\n" + cell.text

    header_footer_text = ""
    for sec in document.sections:
        if not sec.header.is_linked_to_previous:
            header_footer_text += "\n" + "\n".join(p.text for p in sec.header.paragraphs if p.text)
        if not sec.footer.is_linked_to_previous:
            header_footer_text += "\n" + "\n".join(p.text for p in sec.footer.paragraphs if p.text)

    hf_has_email = bool(EMAIL_RE.search(header_footer_text))
    body_has_email = bool(EMAIL_RE.search(body_text))
    hf_has_phone = bool(PHONE_RE.search(header_footer_text))
    body_has_phone = bool(PHONE_RE.search(body_text))
    contact_in_header_footer = (hf_has_email and not body_has_email) or (hf_has_phone and not body_has_phone)

    return {
        "format": "DOCX",
        "page_count": max(1, len(document.sections)),
        "extracted_chars": len((body_text + header_footer_text).strip()),
        "multi_column_pages": [1] if multi_column_sections > 0 else [],
        "table_pages": [1] if table_count > 0 else [],
        "table_count": table_count,
        "textbox_pages": [1] if text_box_count > 0 else [],
        "text_box_count": text_box_count,
        "image_count": image_count,
        "column_split_rows": 0,
        "upward_y_jumps": 0,
        "standard_fonts": sorted(standard_fonts),
        "non_standard_fonts": sorted(non_standard_fonts),
        "encoding_warnings": [],
        "contact_in_header_footer": contact_in_header_footer,
    }


def _analyze_section_headers(text: str) -> Dict[str, Any]:
    """Evaluate resume section headers for ATS standardness and decorative pollution."""
    standard_headings: List[str] = []
    unconventional_headings: List[str] = []
    decorated_headings: List[str] = []
    found_core_keys: Set[str] = set()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or len(line) > 45:
            continue
        # Skip bullet points, contact lines, URLs, or sentence-like lines ending in period
        if line[0] in "•▪●◦■-*" or "@" in line or "http" in line.lower() or line.endswith("."):
            continue

        # Check if heading has decorative symbols/emojis/borders
        has_decoration = any(_is_decorative_or_pua_char(ch)[0] for ch in line) or bool(
            re.search(r"^[=~\*#|]{2,}|[=~\*#|]{2,}$", line)
        )

        # Normalize to check against standard aliases
        stripped = re.sub(r"[^a-zA-Z&/\s]", " ", line).lower().replace("&", "and")
        normalized = re.sub(r"\s+", " ", stripped).strip()
        if not normalized or len(normalized) < 3:
            continue

        matched_key = None
        for key, group in SECTION_HEADINGS.items():
            if normalized in group:
                matched_key = key
                break

        if matched_key or normalized in STANDARD_HEADING_ALIASES:
            if matched_key:
                found_core_keys.add(matched_key)
            if has_decoration:
                decorated_headings.append(line)
            else:
                standard_headings.append(line)
        elif normalized in UNCONVENTIONAL_HEADINGS:
            unconventional_headings.append(line)
        elif (line.isupper() or line.endswith(":")) and 1 <= len(normalized.split()) <= 4:
            # All-caps or colon-terminated short title that does not match standard headings
            if not DATE_RE.search(line) and not PHONE_RE.search(line):
                unconventional_headings.append(line)

    return {
        "standard_headings": list(dict.fromkeys(standard_headings)),
        "unconventional_headings": list(dict.fromkeys(unconventional_headings)),
        "decorated_headings": list(dict.fromkeys(decorated_headings)),
        "found_core_keys": sorted(found_core_keys),
    }


def _analyze_character_encoding(text: str) -> Dict[str, Any]:
    """Scan extracted text for encoding defects, CID codes, PUA glyphs, and icon symbols."""
    cid_matches = CID_PATTERN.findall(text)
    replacement_count = 0
    pua_count = 0
    icon_emoji_count = 0
    problematic_samples: List[str] = []

    for ch in text:
        flagged, kind = _is_decorative_or_pua_char(ch)
        if not flagged:
            continue
        if kind == "replacement":
            replacement_count += 1
        elif kind == "pua":
            pua_count += 1
        elif kind == "icon_emoji":
            icon_emoji_count += 1

        if len(problematic_samples) < 8:
            label = f"U+{ord(ch):04X}" if kind in ("replacement", "pua") else ch
            if label not in problematic_samples:
                problematic_samples.append(label)

    if cid_matches and len(problematic_samples) < 8:
        problematic_samples.append(cid_matches[0])

    return {
        "cid_count": len(cid_matches),
        "replacement_count": replacement_count,
        "pua_count": pua_count,
        "icon_emoji_count": icon_emoji_count,
        "problematic_samples": problematic_samples,
    }


def _get_compliance_rating(score: int) -> str:
    """Map numeric 0-100 ATS compliance score to a descriptive compliance grade."""
    if score >= 85:
        return "ATS Compliant"
    if score >= 70:
        return "Good Compatibility"
    if score >= 50:
        return "Moderate Risk"
    return "High Rejection Risk"


def audit_ats_compliance(
    filepath: Optional[str] = None,
    resume_text: Optional[str] = None,
    resume_sections: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Perform a full structural ATS compliance audit on a resume file and/or text.

    Inspects PDF or DOCX layout structures without altering the existing
    extraction pipeline, evaluates font encoding and character readability,
    audits section heading and contact info standardness, and returns a
    documented 0-100 compatibility score with highlighted issues and actionable tips.
    """
    text = resume_text or ""
    ext = os.path.splitext(filepath)[1].lower() if filepath else ""

    struct_info: Optional[Dict[str, Any]] = None
    if filepath and os.path.exists(filepath):
        if ext == ".pdf":
            struct_info = _inspect_pdf_structure(filepath)
        elif ext == ".docx":
            struct_info = _inspect_docx_structure(filepath)

    if struct_info is None:
        # Plain-text or fallback mode when file is absent or unreadable mock bytes
        struct_info = {
            "format": ext[1:].upper() if ext in (".pdf", ".docx") else "TEXT",
            "page_count": 1,
            "extracted_chars": len(text.strip()),
            "multi_column_pages": [],
            "table_pages": [],
            "table_count": 0,
            "textbox_pages": [],
            "text_box_count": 0,
            "image_count": 0,
            "column_split_rows": 0,
            "upward_y_jumps": 0,
            "standard_fonts": [],
            "non_standard_fonts": [],
            "encoding_warnings": [],
            "contact_in_header_footer": False,
        }

    findings: List[Dict[str, str]] = []
    recommendations: List[str] = []

    # ------------------------------------------------------------------
    # 1. Layout & Structural Parseability (max 40 points)
    # ------------------------------------------------------------------
    layout_max = SCORING_WEIGHTS["Layout & Structural Parseability"]
    layout_score = layout_max

    stripped_len = len(text.strip())
    is_scanned_or_empty = stripped_len < 40 or (
        struct_info["format"] == "PDF"
        and stripped_len < 150
        and (struct_info["image_count"] > 0 or struct_info["extracted_chars"] < 80)
    )

    lines = [line for line in text.splitlines() if line.strip()]
    textual_columnar_lines = sum(
        1 for line in lines if len(re.findall(r"\s{4,}|\t", line)) >= 2
    )

    has_multi_col = len(struct_info["multi_column_pages"]) > 0
    has_tables = struct_info["table_count"] > 0 or len(struct_info["table_pages"]) > 0
    has_textboxes = struct_info["text_box_count"] > 0 or len(struct_info["textbox_pages"]) > 0
    has_images = struct_info["image_count"] > 0

    if is_scanned_or_empty:
        layout_score = 0
        findings.append({
            "category": "Layout & Structural Parseability",
            "severity": "high",
            "element": "Image-Based / Minimal Text Document",
            "location": "Document Body",
            "detail": "Very little machine-readable text could be extracted; the file may be scanned or image-based.",
            "recommendation": "Export a text-selectable PDF directly from Word, Google Docs, or LaTeX instead of scanning or exporting flat images.",
        })
        recommendations.append("Export a true text-based PDF or DOCX; legacy ATS cannot read scanned images.")
    else:
        if has_multi_col:
            layout_score -= 15
            pages_str = ", ".join(str(p) for p in struct_info["multi_column_pages"])
            findings.append({
                "category": "Layout & Structural Parseability",
                "severity": "high",
                "element": "Multi-Column Text Flow",
                "location": f"Page(s) {pages_str}",
                "detail": (
                    f"Detected parallel multi-column text flow ({struct_info['column_split_rows']} split rows, "
                    f"{struct_info['upward_y_jumps']} column reading-order jumps)."
                ),
                "recommendation": "Convert the layout to a linear single-column structure so ATS parsers read sections top-to-bottom in exact order.",
            })
            recommendations.append("Use a single-column layout instead of side-by-side columns so Workday/Taleo read lines in order.")

        if has_tables:
            layout_score -= 12
            pages_str = ", ".join(str(p) for p in struct_info["table_pages"]) or "Document Body"
            findings.append({
                "category": "Layout & Structural Parseability",
                "severity": "high",
                "element": f"Table / Grid Cells ({struct_info['table_count']} detected)",
                "location": f"Page(s) {pages_str}" if struct_info["format"] == "PDF" else "Document Body",
                "detail": "Tables or bordered grid cells detected. Legacy ATS parsers frequently scramble or drop text inside table cells.",
                "recommendation": "Replace layout tables with standard paragraphs and tab stops/bullet lists.",
            })
            recommendations.append("Remove tables and grid borders; format entries using standard single-column paragraphs and bullet points.")

        if has_textboxes:
            layout_score -= 10
            findings.append({
                "category": "Layout & Structural Parseability",
                "severity": "high",
                "element": f"Floating Text Boxes / Frames ({struct_info['text_box_count']} detected)",
                "location": "Document Layout",
                "detail": "Floating text boxes or Form XObject containers were detected. Many ATS ignore floating box layers completely.",
                "recommendation": "Move all text out of floating text boxes or callout shapes into the normal document flow.",
            })
            recommendations.append("Avoid floating text boxes or shapes; keep all content inside the standard document body.")

        if has_images:
            img_penalty = 8 if struct_info["image_count"] > 2 else 5
            layout_score -= img_penalty
            findings.append({
                "category": "Layout & Structural Parseability",
                "severity": "medium",
                "element": f"Embedded Graphics / Images ({struct_info['image_count']} detected)",
                "location": "Document Media",
                "detail": "Embedded images, photos, or graphic skill bars detected. Robots cannot extract skill levels or text from graphics.",
                "recommendation": "Remove profile photos, logos, and visual skill bars; express proficiency with plain text keywords.",
            })
            recommendations.append("Remove embedded images, photos, and graphical skill charts in favor of plain text.")

        if not has_multi_col and not has_tables and textual_columnar_lines >= 3:
            layout_score -= 8
            findings.append({
                "category": "Layout & Structural Parseability",
                "severity": "medium",
                "element": "Wide Tabular Whitespace Alignment",
                "location": "Extracted Text",
                "detail": f"Found {textual_columnar_lines} lines with multiple wide whitespace/tab gaps suggesting multi-column alignment.",
                "recommendation": "Avoid multi-column tab spacing; stack items vertically under clean section headings.",
            })
            recommendations.append("Eliminate multi-column whitespace alignment so lines do not merge across columns.")

        if layout_score == layout_max:
            findings.append({
                "category": "Layout & Structural Parseability",
                "severity": "pass",
                "element": "Single-Column Linear Flow",
                "location": "All Pages",
                "detail": "Clean linear single-column structure detected with no blocking tables, text boxes, or embedded graphics.",
                "recommendation": "",
            })

    layout_score = max(0, min(layout_max, layout_score))

    # Determine layout classification label
    if is_scanned_or_empty:
        layout_type = "Image-Based / Scanned"
    elif has_multi_col and (has_tables or has_textboxes):
        layout_type = "Complex (Multi-Column & Tables/Boxes)"
    elif has_multi_col or textual_columnar_lines >= 3:
        layout_type = "Multi-Column"
    elif has_tables:
        layout_type = "Tabular"
    elif has_textboxes:
        layout_type = "Complex (Text Boxes)"
    else:
        layout_type = "Single-Column"

    # ------------------------------------------------------------------
    # 2. Font & Character Encoding (max 30 points)
    # ------------------------------------------------------------------
    font_max = SCORING_WEIGHTS["Font & Character Encoding"]
    font_score = font_max

    char_audit = _analyze_character_encoding(text)
    non_std_fonts = struct_info["non_standard_fonts"]

    if non_std_fonts:
        font_score -= min(20, 10 * len(non_std_fonts))
        findings.append({
            "category": "Font & Character Encoding",
            "severity": "high",
            "element": f"Non-Standard / Icon Fonts ({', '.join(non_std_fonts[:4])})",
            "location": "Typography",
            "detail": "Detected decorative, icon, or custom glyph fonts that frequently render as garbled characters in ATS.",
            "recommendation": "Switch to universally parseable system fonts such as Arial, Calibri, Helvetica, Georgia, or Times New Roman.",
        })
        recommendations.append("Use standard ATS-friendly fonts (Arial, Calibri, Helvetica, Georgia, or Times New Roman) instead of icon or decorative fonts.")

    if struct_info["encoding_warnings"] or char_audit["cid_count"] > 0:
        font_score -= 15
        detail_msg = (
            f"Detected {char_audit['cid_count']} unmapped '(cid:...)' glyph references."
            if char_audit["cid_count"] > 0
            else struct_info["encoding_warnings"][0]
        )
        findings.append({
            "category": "Font & Character Encoding",
            "severity": "high",
            "element": "Font Encoding / ToUnicode Mapping Defect",
            "location": "Character Stream",
            "detail": detail_msg,
            "recommendation": "Re-export the PDF with standard embedded TrueType fonts and UTF-8 text encoding.",
        })
        recommendations.append("Re-export your PDF from Word or Google Docs using standard TrueType fonts so characters map cleanly to Unicode.")

    if char_audit["replacement_count"] > 0 or char_audit["pua_count"] > 0:
        font_score -= 12
        findings.append({
            "category": "Font & Character Encoding",
            "severity": "high",
            "element": f"Unparseable Symbols / Private-Use Glyphs ({', '.join(char_audit['problematic_samples'][:4])})",
            "location": "Extracted Characters",
            "detail": (
                f"Detected {char_audit['pua_count']} Private-Use icon glyphs and "
                f"{char_audit['replacement_count']} replacement/null characters."
            ),
            "recommendation": "Replace custom font icons and special glyphs with standard ASCII text or simple bullet symbols (• or -).",
        })
        recommendations.append("Replace icon glyphs and unparseable Unicode characters with plain text labels or standard bullets ('-' or '•').")

    if char_audit["icon_emoji_count"] > 0:
        font_score -= 6
        findings.append({
            "category": "Font & Character Encoding",
            "severity": "medium",
            "element": f"Decorative Icons / Emojis ({char_audit['icon_emoji_count']} found)",
            "location": "Document Text",
            "detail": "Decorative icons or emojis (e.g. phone/email symbols or stars) may corrupt adjacent contact text in legacy ATS.",
            "recommendation": "Use explicit text labels like 'Email:', 'Phone:', and 'LinkedIn:' instead of graphic icons.",
        })
        recommendations.append("Remove emojis and pictographic icons; use clean text labels like 'Email:' and 'Phone:'.")

    if font_score == font_max:
        fonts_note = (
            f"Standard fonts detected ({', '.join(struct_info['standard_fonts'][:4])})."
            if struct_info["standard_fonts"]
            else "All characters decode cleanly with no glyph or encoding errors."
        )
        findings.append({
            "category": "Font & Character Encoding",
            "severity": "pass",
            "element": "Clean Font & Character Encoding",
            "location": "Document Text",
            "detail": fonts_note,
            "recommendation": "",
        })

    font_score = max(0, min(font_max, font_score))

    # ------------------------------------------------------------------
    # 3. Header & Contact Info Standardness (max 30 points)
    # ------------------------------------------------------------------
    header_max = SCORING_WEIGHTS["Header & Contact Info Standardness"]
    header_analysis = _analyze_section_headers(text)

    # Core section header points (up to 18)
    core_keys = set(header_analysis["found_core_keys"])
    core_points = 0
    if "experience" in core_keys or "projects" in core_keys:
        core_points += 4
    if "education" in core_keys:
        core_points += 4
    if "skills" in core_keys:
        core_points += 4

    # Check if Experience specifically exists or optional Projects fallback
    if "experience" in core_keys and "projects" in core_keys:
        core_points += 2  # bonus depth up to 14 -> let's calibrate to 18 cleanly:
    # Actually make core_points deterministic out of 12, and heading cleanliness out of 6 = 18!
    core_points = min(
        12,
        (4 if ("experience" in core_keys or "projects" in core_keys) else 0)
        + (4 if "education" in core_keys else 0)
        + (4 if "skills" in core_keys else 0),
    )

    heading_style_points = 6
    unconv = header_analysis["unconventional_headings"]
    deco = header_analysis["decorated_headings"]

    if unconv:
        heading_style_points -= min(6, 3 * len(unconv))
        findings.append({
            "category": "Header & Contact Info Standardness",
            "severity": "medium",
            "element": f"Unconventional Section Headings ({', '.join(unconv[:4])})",
            "location": "Section Headers",
            "detail": "Creative or non-standard section titles may prevent ATS from categorizing your experience, skills, or education.",
            "recommendation": "Rename creative headings to standard ATS titles like 'Work Experience', 'Education', 'Technical Skills', and 'Projects'.",
        })
        recommendations.append("Use standard section headings ('Professional Experience', 'Education', 'Skills', 'Projects') instead of creative titles.")

    if deco:
        heading_style_points -= min(4, 2 * len(deco))
        findings.append({
            "category": "Header & Contact Info Standardness",
            "severity": "medium",
            "element": f"Decorated Section Headings ({', '.join(deco[:3])})",
            "location": "Section Headers",
            "detail": "Symbols, emojis, or ASCII borders in headings can break automated section boundary detection.",
            "recommendation": "Keep section headers plain text (e.g., 'PROFESSIONAL EXPERIENCE') without leading icons or border lines.",
        })
        recommendations.append("Strip emojis or decorative characters from section headings.")

    if core_points < 12:
        missing_core = []
        if "experience" not in core_keys and "projects" not in core_keys:
            missing_core.append("Experience / Projects")
        if "education" not in core_keys:
            missing_core.append("Education")
        if "skills" not in core_keys:
            missing_core.append("Skills")
        if missing_core:
            findings.append({
                "category": "Header & Contact Info Standardness",
                "severity": "medium",
                "element": f"Missing Standard Core Headings ({', '.join(missing_core)})",
                "location": "Section Headers",
                "detail": "Core ATS section headers could not be unambiguously matched.",
                "recommendation": f"Include clear standard headings for: {', '.join(missing_core)}.",
            })
            recommendations.append(f"Ensure standard top-level headings exist for: {', '.join(missing_core)}.")

    heading_style_points = max(0, heading_style_points)

    # Contact Info Standardness (max 12 points)
    email_found = bool(EMAIL_RE.search(text))
    phone_found = bool(PHONE_RE.search(text))
    profile_found = bool(LINK_RE.search(text))

    contact_points = (5 if email_found else 0) + (4 if phone_found else 0) + (3 if profile_found else 0)

    if not email_found:
        findings.append({
            "category": "Header & Contact Info Standardness",
            "severity": "high",
            "element": "Missing Plain-Text Email",
            "location": "Contact Block",
            "detail": "No valid email address was extracted as plain text.",
            "recommendation": "Include your email address in plain text near the top of the document body.",
        })
        recommendations.append("Place your email address in plain text at the top of the main resume body.")

    if not phone_found:
        findings.append({
            "category": "Header & Contact Info Standardness",
            "severity": "medium",
            "element": "Missing Plain-Text Phone Number",
            "location": "Contact Block",
            "detail": "No standard phone number was detected in plain text.",
            "recommendation": "Include a cleanly formatted phone number in plain text.",
        })
        recommendations.append("Add a plain-text phone number in the main body header block.")

    if struct_info["contact_in_header_footer"]:
        contact_points = max(0, contact_points - 4)
        findings.append({
            "category": "Header & Contact Info Standardness",
            "severity": "high",
            "element": "Contact Details in Document Header/Footer",
            "location": "Page Header / Footer",
            "detail": "Email or phone number is placed inside the DOCX page header/footer instead of the document body.",
            "recommendation": "Move contact information into the main body at the top of page 1 so legacy ATS do not skip it.",
        })
        recommendations.append("Move contact information out of the page header/footer into the top of the main document body.")

    header_contact_score = max(0, min(header_max, core_points + heading_style_points + contact_points))

    if header_contact_score >= 26 and not unconv and not deco and not struct_info["contact_in_header_footer"]:
        findings.append({
            "category": "Header & Contact Info Standardness",
            "severity": "pass",
            "element": "Standard Headings & Parseable Contact Block",
            "location": "Headers & Contact",
            "detail": "Recognized standard section headers and plain-text contact fields found in main body.",
            "recommendation": "",
        })

    # ------------------------------------------------------------------
    # Totals, Highlighted Problems & Actionable Output
    # ------------------------------------------------------------------
    overall_score = layout_score + font_score + header_contact_score
    problematic_elements = [f for f in findings if f["severity"] != "pass"]

    if not recommendations:
        recommendations.append(
            "Your document structure, font encoding, and headings follow ATS best practices for reliable automated parsing."
        )

    breakdown = {
        "Layout & Structural Parseability": {
            "score": layout_score,
            "max": layout_max,
            "percentage": round(layout_score / layout_max * 100),
        },
        "Font & Character Encoding": {
            "score": font_score,
            "max": font_max,
            "percentage": round(font_score / font_max * 100),
        },
        "Header & Contact Info Standardness": {
            "score": header_contact_score,
            "max": header_max,
            "percentage": round(header_contact_score / header_max * 100),
        },
    }

    return {
        "overall_score": overall_score,
        "compliance_rating": _get_compliance_rating(overall_score),
        "file_format": struct_info["format"],
        "layout_type": layout_type,
        "breakdown": breakdown,
        "scoring_documentation": SCORING_WEIGHTS,
        "structural_findings": findings,
        "problematic_elements": problematic_elements,
        "fonts_detected": {
            "standard": struct_info["standard_fonts"],
            "non_standard": non_std_fonts,
            "encoding_warnings": struct_info["encoding_warnings"],
            "char_defects": char_audit,
        },
        "headers_analysis": {
            "standard_headings": header_analysis["standard_headings"],
            "unconventional_headings": unconv,
            "decorated_headings": deco,
        },
        "contact_analysis": {
            "email_found": email_found,
            "phone_found": phone_found,
            "profile_link_found": profile_found,
            "in_header_footer": struct_info["contact_in_header_footer"],
        },
        "layout_metrics": {
            "page_count": struct_info["page_count"],
            "multi_column_pages": struct_info["multi_column_pages"],
            "table_count": struct_info["table_count"],
            "text_box_count": struct_info["text_box_count"],
            "image_count": struct_info["image_count"],
            "column_split_rows": struct_info["column_split_rows"],
            "upward_y_jumps": struct_info["upward_y_jumps"],
        },
        "recommendations": list(dict.fromkeys(recommendations)),
    }
