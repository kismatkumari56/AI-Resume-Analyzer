"""Diversity & Bias-Free Resume Anonymization Engine (Issue #85).

Implements Blind Screening Mode by identifying and redacting personally
identifiable information (PII) and demographic bias proxies using NER cues
and structured regex patterns, while preserving 100% of technical skills,
achievements, project details, and work experience content.
"""

from datetime import date
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from fpdf import FPDF

from analyzer.section_detector import extract_sections, normalize_heading
from analyzer.skills_extractor import SKILLS, extract_skills

# Redaction placeholders
PLACEHOLDER_CANDIDATE = "[REDACTED CANDIDATE]"
PLACEHOLDER_EMAIL = "[REDACTED EMAIL]"
PLACEHOLDER_PHONE = "[REDACTED PHONE]"
PLACEHOLDER_LINK = "[REDACTED LINK]"
PLACEHOLDER_LOCATION = "[REDACTED LOCATION]"
PLACEHOLDER_PRONOUN = "[REDACTED PRONOUN]"
PLACEHOLDER_DEMOGRAPHIC = "[REDACTED DEMOGRAPHIC]"
PLACEHOLDER_YEAR = "[REDACTED YEAR]"
PLACEHOLDER_DOB = "[REDACTED DOB]"

# Core technical tokens that must NEVER be mistaken for a person's name
PROTECTED_TECH_TERMS: Set[str] = {s.lower() for s in SKILLS} | {
    "resume", "curriculum", "vitae", "cv", "summary", "objective",
    "experience", "education", "skills", "projects", "certifications",
    "achievements", "engineer", "developer", "analyst", "scientist",
    "architect", "manager", "intern", "student", "lead", "senior",
    "junior", "staff", "software", "backend", "frontend", "fullstack",
    "full", "stack", "data", "cloud", "devops", "machine", "learning",
    "deep", "artificial", "intelligence", "computer", "science",
    "technology", "bachelor", "master", "university", "college",
    "institute", "github", "linkedin", "email", "phone", "address",
    "contact", "profile", "portfolio", "declaration", "references",
    "redacted", "candidate", "location", "pronoun", "demographic", "year", "dob",
}

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

# Strict phone regex: requires separators/plus/parens and 10+ digits so year ranges
# such as "2021 - 2025" are never misclassified as phone numbers.
PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[\s.-]?\(?\d{2,5}\)?[\s.-]?\d{3,5}(?:[\s.-]?\d{3,5})+"
    r"|(?:\(\d{2,5}\)[\s.-]?|\d{3}[\s.-])\d{3,4}[\s.-]\d{4}"
    r"|\+\d{10,15}"
    r"|\b\d{10}\b"
    r")(?!\w)"
)

SOCIAL_LINK_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:linkedin\.com/in|github\.com|twitter\.com|x\.com|"
    r"facebook\.com|instagram\.com|behance\.net|dribbble\.com|kaggle\.com|medium\.com)"
    r"/[^\s|,;)\]>]+",
    re.IGNORECASE,
)

# Personal pronouns indicating gender
PRONOUN_RE = re.compile(
    r"\b(?:he|him|his|himself|she|her|hers|herself)\b",
    re.IGNORECASE,
)

# Honorific titles & explicit gender/marital labels
GENDER_TITLE_RE = re.compile(
    r"\b(?:Mr\.?|Mrs\.?|Ms\.?|Miss|Mx\.?|Shri|Smt\.?)\s+(?=[A-Z\[])",
)
EXPLICIT_DEMOGRAPHIC_LABEL_RE = re.compile(
    r"\b(?:Gender|Sex|Marital\s+Status|Nationality|Citizenship|Visa\s+Status|Religion)"
    r"\s*[:\-]\s*[^\n|,;]+",
    re.IGNORECASE,
)
GENDER_WORD_RE = re.compile(
    r"\b(?:male|female|non-binary|transgender)\b",
    re.IGNORECASE,
)

NATIONALITY_DEMONYMS_RE = re.compile(
    r"\b(?:Indian|American|British|Canadian|Australian|Pakistani|Bangladeshi|"
    r"Nigerian|Kenyan|Brazilian|Mexican|Chinese|Japanese|Korean|Vietnamese|"
    r"Filipino|Russian|Ukrainian|Polish|Irish|Scottish|Welsh|Italian|Dutch|"
    r"Swedish|Norwegian|Danish|Swiss|Austrian|Belgian|Portuguese|Turkish|"
    r"Egyptian|Iranian|Saudi|Emirati|Israeli|Indonesian|Malaysian|Singaporean)"
    r"(?:\s+(?:citizen|national))?\b",
    re.IGNORECASE,
)

# Explicit DOB / Age markers
DOB_AGE_RE = re.compile(
    r"\b(?:Date\s+of\s+Birth|DOB|Birth\s*date|Born)\s*[:\-]\s*[^\n|,;]+|"
    r"\bAge\s*[:\-]\s*\d{1,3}\b|"
    r"\b\d{1,2}\s+years?\s+old\b",
    re.IGNORECASE,
)

# Physical address / location markers (require ':'/'-' on field labels to avoid
# matching technical phrases such as "location tracking" or "address validation")
LABELED_LOCATION_RE = re.compile(
    r"(?:\b(?:Address|Mailing\s+Address|Current\s+Address|Permanent\s+Address|"
    r"Location|Residence|Hometown|City)\s*[:\-]\s*|"
    r"\b(?:Based|Located)\s+in\s+)"
    r"[A-Za-z0-9#.,\-/\s]{3,70}?(?=\n|\||$)",
    re.IGNORECASE,
)

STREET_ADDRESS_RE = re.compile(
    r"\b\d{1,5}[A-Za-z]?\s+(?:[A-Z][A-Za-z0-9.\-]+\s+){1,3}"
    r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Lane|Ln\.?|"
    r"Drive|Dr\.?|Court|Ct\.?|Way|Parkway|Pkwy|Nagar|Colony|Sector)\b"
    r"(?:,\s*(?:Apt|Apartment|Suite|Ste|Unit|Flat)\s*[A-Za-z0-9\-]+)?",
    re.IGNORECASE,
)

CITY_STATE_ZIP_RE = re.compile(
    r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?),\s*"
    r"(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|"
    r"MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|SD|TN|TX|UT|VT|"
    r"VA|WA|WV|WI|WY|DC|UK|USA|US|India|Canada|Germany|France|Australia|Singapore|"
    r"Karnataka|Maharashtra|Tamil Nadu|Telangana|Uttar Pradesh|West Bengal|"
    r"Gujarat|Rajasthan|Kerala|Haryana|Punjab)"
    r"(?:\s+\d{5,6})?\b"
)

KNOWN_LOCATIONS_RE = re.compile(
    r"\b(?:Bengaluru|Bangalore|Mumbai|New Delhi|Delhi|Hyderabad|Chennai|Pune|"
    r"Kolkata|Ahmedabad|Noida|Gurgaon|Gurugram|Jaipur|San Francisco|New York|"
    r"Seattle|Austin|Boston|Chicago|Los Angeles|London|Toronto|Vancouver|"
    r"Berlin|Munich|Paris|Singapore|Sydney|Melbourne|Dubai|Tokyo)\b",
    re.IGNORECASE,
)

EXPLICIT_NAME_LABEL_RE = re.compile(
    r"\b(?:Candidate\s+Name|Full\s+Name|Name)\s*[:\-]\s*([A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+){0,3})"
)

ACADEMIC_LINE_HINT_RE = re.compile(
    r"\b(?:b\.?tech|b\.?e\.?|b\.?s\.?|b\.?sc|b\.?a\.?|bachelor|m\.?tech|m\.?s\.?|"
    r"m\.?sc|mba|master|ph\.?d|diploma|university|college|institute|school|"
    r"graduated|graduation|class\s+of|passing\s+year|batch\s+of|gpa|cgpa)\b",
    re.IGNORECASE,
)
YEAR_4_RE = re.compile(r"\b(?:19\d{2}|20\d{2})\b")


def _extract_candidate_name_tokens(resume_text: str) -> Tuple[List[str], str]:
    """Identify candidate full name and safe name parts via optional NER + top-header heuristics."""
    candidates: List[str] = []
    ner_engine = "heuristic-ner+regex"

    # 1. Explicit "Name: First Last" label anywhere
    for m in EXPLICIT_NAME_LABEL_RE.finditer(resume_text):
        val = m.group(1).strip()
        if val and val.lower() not in PROTECTED_TECH_TERMS:
            candidates.append(val)

    # 2. Optional spaCy PERSON NER when installed
    try:
        import spacy  # type: ignore

        nlp = spacy.load("en_core_web_sm")
        doc = nlp(resume_text[:1000])
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                ent_clean = ent.text.strip()
                words = [w.lower() for w in ent_clean.split()]
                if 1 <= len(words) <= 4 and not any(w in PROTECTED_TECH_TERMS for w in words):
                    candidates.append(ent_clean)
        ner_engine = "spacy+regex"
    except Exception:
        pass

    # 3. Deterministic header-line person name heuristic (first 4 non-empty lines)
    non_empty_lines = [l.strip() for l in resume_text.splitlines() if l.strip()]
    for line in non_empty_lines[:4]:
        if normalize_heading(line) is not None:
            break
        # Strip contact separators e.g. "Priya Sharma | priya@example.com"
        head_part = re.split(r"[|•·]|(?:\s{2,})", line)[0].strip()
        head_part = re.sub(r"^(?:Dr\.?|Mr\.?|Mrs\.?|Ms\.?|Miss)\s+", "", head_part).strip()

        if "@" in head_part or "http" in head_part.lower() or PHONE_RE.search(head_part):
            continue
        if any(ch.isdigit() for ch in head_part):
            continue

        words = re.findall(r"[A-Za-z][A-Za-z'\-]*", head_part)
        # Typical human name: 2 to 4 capitalized words, none matching protected tech/resume words
        if 2 <= len(words) <= 4:
            all_title_or_upper = all(w[0].isupper() for w in words)
            has_protected = any(w.lower() in PROTECTED_TECH_TERMS for w in words)
            if all_title_or_upper and not has_protected:
                candidates.append(" ".join(words))
                break

    # Deduplicate while preserving longest matches first
    unique_full_names = sorted(set(candidates), key=len, reverse=True)
    return unique_full_names, ner_engine


def _redact_education_years(text: str, sections: Dict[str, str]) -> Tuple[str, int]:
    """Redact graduation years (age proxies) in Education and graduation statements."""
    count = 0
    edu_lines = {
        l.strip() for l in (sections.get("education") or "").splitlines() if l.strip()
    }

    out_lines: List[str] = []
    in_education_block = False

    for line in text.splitlines():
        stripped = line.strip()
        heading_key = normalize_heading(stripped)
        if heading_key is not None:
            in_education_block = (heading_key == "education")
            out_lines.append(line)
            continue

        is_academic_line = (
            in_education_block
            or (stripped in edu_lines)
            or bool(ACADEMIC_LINE_HINT_RE.search(stripped))
        )
        if is_academic_line and YEAR_4_RE.search(line):
            new_line, n = YEAR_4_RE.subn(PLACEHOLDER_YEAR, line)
            count += n
            out_lines.append(new_line)
        else:
            out_lines.append(line)

    return "\n".join(out_lines), count


def anonymize_resume(
    resume_text: Optional[str],
    resume_sections: Optional[Dict[str, str]] = None,
    found_skills: Optional[List[str]] = None,
    *,
    raw_skills: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Sanitize a resume by redacting PII and demographic bias markers.

    Preserves technical skills, work achievements, metrics, and project details.
    """
    raw = resume_text or ""
    if not raw.strip():
        return {
            "sanitized_text": raw,
            "redactions": [],
            "redaction_counts": {},
            "total_redactions": 0,
            "preserved_skills": [],
            "skills_intact": True,
            "ner_engine": "heuristic-ner+regex",
        }

    sections = resume_sections if resume_sections is not None else extract_sections(raw)
    if raw_skills is None and found_skills is None:
        raw_skills = extract_skills(raw)
    original_skills = list(found_skills) if found_skills is not None else raw_skills

    sanitized = raw
    redaction_counts: Dict[str, int] = {
        "Candidate Name": 0,
        "Email Address": 0,
        "Phone Number": 0,
        "Social / Profile Links": 0,
        "Location / Address": 0,
        "Personal Pronouns": 0,
        "Gender & Nationality": 0,
        "Age / Graduation Year": 0,
    }
    redaction_log: List[Dict[str, Any]] = []

    def apply_redaction(pattern: re.Pattern, placeholder: str, category: str, text_in: str) -> str:
        matches = pattern.findall(text_in)
        if not matches:
            return text_in
        text_out, n = pattern.subn(placeholder, text_in)
        if n > 0:
            redaction_counts[category] += n
            sample = matches[0] if isinstance(matches[0], str) else str(matches[0])
            redaction_log.append({
                "category": category,
                "placeholder": placeholder,
                "count": n,
                "sample": sample[:40],
            })
        return text_out

    # 1. Redact explicit emails, social links, and phone numbers first
    sanitized = apply_redaction(EMAIL_RE, PLACEHOLDER_EMAIL, "Email Address", sanitized)
    sanitized = apply_redaction(SOCIAL_LINK_RE, PLACEHOLDER_LINK, "Social / Profile Links", sanitized)
    sanitized = apply_redaction(PHONE_RE, PLACEHOLDER_PHONE, "Phone Number", sanitized)

    # 2. Redact explicit DOB & age proxies, then Education graduation years
    sanitized = apply_redaction(DOB_AGE_RE, PLACEHOLDER_DOB, "Age / Graduation Year", sanitized)
    sanitized, grad_year_count = _redact_education_years(sanitized, sections)
    if grad_year_count > 0:
        redaction_counts["Age / Graduation Year"] += grad_year_count
        redaction_log.append({
            "category": "Age / Graduation Year",
            "placeholder": PLACEHOLDER_YEAR,
            "count": grad_year_count,
            "sample": "Graduation / Academic Year",
        })

    # 3. Redact candidate name (full names + safe name tokens not overlapping tech terms)
    candidate_names, ner_engine = _extract_candidate_name_tokens(raw)
    name_tokens_to_redact: List[str] = list(candidate_names)
    for full_name in candidate_names:
        for part in full_name.split():
            if len(part) >= 3 and part.lower() not in PROTECTED_TECH_TERMS:
                name_tokens_to_redact.append(part)

    # Sort longest first so "Priya Sharma" is replaced before "Priya" or "Sharma"
    seen_patterns: Set[str] = set()
    for token in sorted(set(name_tokens_to_redact), key=len, reverse=True):
        key_low = token.lower()
        if key_low in seen_patterns:
            continue
        seen_patterns.add(key_low)
        name_pat = re.compile(r"(?<!\[)\b" + re.escape(token) + r"\b(?:'s)?", re.IGNORECASE)
        sanitized = apply_redaction(name_pat, PLACEHOLDER_CANDIDATE, "Candidate Name", sanitized)

    # 4. Redact physical addresses and geographic location markers
    sanitized = apply_redaction(LABELED_LOCATION_RE, PLACEHOLDER_LOCATION, "Location / Address", sanitized)
    sanitized = apply_redaction(STREET_ADDRESS_RE, PLACEHOLDER_LOCATION, "Location / Address", sanitized)
    sanitized = apply_redaction(CITY_STATE_ZIP_RE, PLACEHOLDER_LOCATION, "Location / Address", sanitized)
    sanitized = apply_redaction(KNOWN_LOCATIONS_RE, PLACEHOLDER_LOCATION, "Location / Address", sanitized)

    # 5. Redact explicit gender/nationality labels, titles, demographic markers, and pronouns
    sanitized = apply_redaction(EXPLICIT_DEMOGRAPHIC_LABEL_RE, PLACEHOLDER_DEMOGRAPHIC, "Gender & Nationality", sanitized)
    sanitized = apply_redaction(GENDER_TITLE_RE, PLACEHOLDER_DEMOGRAPHIC + " ", "Gender & Nationality", sanitized)
    sanitized = apply_redaction(GENDER_WORD_RE, PLACEHOLDER_DEMOGRAPHIC, "Gender & Nationality", sanitized)
    sanitized = apply_redaction(NATIONALITY_DEMONYMS_RE, PLACEHOLDER_DEMOGRAPHIC, "Gender & Nationality", sanitized)
    sanitized = apply_redaction(PRONOUN_RE, PLACEHOLDER_PRONOUN, "Personal Pronouns", sanitized)

    # 6. Verify integrity of technical skills on the sanitized output
    # Exclude tokens derived purely from redacted email/social URLs (e.g. github.com/user -> GitHub)
    text_without_contact_urls = SOCIAL_LINK_RE.sub(" ", EMAIL_RE.sub(" ", raw))
    baseline_skills = (original_skills if text_without_contact_urls == raw
                       else extract_skills(text_without_contact_urls))
    if found_skills is not None and text_without_contact_urls != raw:
        # Preserve any caller-supplied skills except those appearing solely inside redacted contact URLs
        baseline_set = set(baseline_skills)
        url_only_skills = set(raw_skills if raw_skills is not None else extract_skills(raw)) - baseline_set
        expected_skills = [s for s in original_skills if s not in url_only_skills]
    else:
        expected_skills = baseline_skills

    if sanitized == raw and raw_skills is not None:
        preserved_skills = raw_skills
    elif sanitized == text_without_contact_urls and text_without_contact_urls != raw:
        preserved_skills = baseline_skills
    else:
        preserved_skills = extract_skills(sanitized)
    missing_after_redaction = [s for s in expected_skills if s not in preserved_skills]
    skills_intact = len(missing_after_redaction) == 0
    total_redactions = sum(redaction_counts.values())

    return {
        "sanitized_text": sanitized,
        "redactions": redaction_log,
        "redaction_counts": {k: v for k, v in redaction_counts.items() if v > 0},
        "total_redactions": total_redactions,
        "preserved_skills": preserved_skills,
        "skills_intact": skills_intact,
        "ner_engine": ner_engine,
    }


def _pdf_write(pdf: FPDF, text: str) -> None:
    safe = str(text).encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 6, safe, new_x="LMARGIN", new_y="NEXT")


def build_blind_screening_pdf(payload: Dict[str, Any]) -> bytes:
    """Generate a clean, bias-free Blind-Screening PDF report from anonymized resume data."""
    pdf = FPDF()
    pdf.add_page()

    purple = (112, 84, 217)
    dark_text = (40, 40, 60)

    # Banner header
    pdf.set_fill_color(*purple)
    pdf.rect(0, 0, pdf.w, 30, "F")
    pdf.set_xy(pdf.l_margin, 8)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Blind-Screening Anonymized Resume", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, "Bias-Free Candidate Review (PII Redacted) | " + date.today().strftime("%d %B %Y"))
    pdf.set_y(36)
    pdf.set_text_color(*dark_text)

    anonymized = payload.get("anonymized") if isinstance(payload.get("anonymized"), dict) else payload
    sanitized_text = anonymized.get("sanitized_text", "")
    total_redactions = anonymized.get("total_redactions", 0)
    redaction_counts = anonymized.get("redaction_counts") or {}
    preserved_skills = anonymized.get("preserved_skills") or payload.get("skills") or []

    # Blind Review Summary
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*purple)
    pdf.cell(0, 8, "Anonymization Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*purple)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(*dark_text)

    _pdf_write(pdf, f"Total PII & Bias Markers Redacted: {total_redactions}")
    if redaction_counts:
        summary_str = ", ".join(f"{cat}: {cnt}" for cat, cnt in redaction_counts.items())
        _pdf_write(pdf, f"Redaction Breakdown: {summary_str}")

    if payload.get("score") is not None:
        _pdf_write(pdf, f"Resume Score: {payload.get('score')} / 100")

    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*purple)
    pdf.cell(0, 8, "Verified Technical Skills (100% Intact)", new_x="LMARGIN", new_y="NEXT")
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(*dark_text)
    _pdf_write(pdf, ", ".join(preserved_skills) or "No matching technical skills detected.")

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*purple)
    pdf.cell(0, 8, "Sanitized Resume Content", new_x="LMARGIN", new_y="NEXT")
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*dark_text)

    if sanitized_text.strip():
        for line in sanitized_text.splitlines():
            _pdf_write(pdf, line if line.strip() else " ")
    else:
        _pdf_write(pdf, "No resume content available.")

    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(120, 120, 140)
    _pdf_write(
        pdf,
        "Generated in Blind Screening Mode by AI Resume Analyzer. "
        "Personal identifiers have been redacted to support unbiased evaluation.",
    )

    return bytes(pdf.output())
