"""Structured Job Description Requirement Extractor (Issue #142).

Parses raw, unstructured job descriptions into clean structured fields:
- required_skills (Must-Have)
- preferred_skills (Nice-to-Have)
- min_experience_years
- education_requirements
- seniority_level

Filters out company EEO/benefits boilerplate and handles varied formatting
(sectioned lists, inline sentences, bulleted lists, and mixed prose).
"""

import re
from typing import Any, Dict, List, Optional, Set

# Weighting constants used for weighted match scoring
REQUIRED_SKILL_WEIGHT = 2.0
PREFERRED_SKILL_WEIGHT = 1.0

# Boilerplate headings/lines to ignore during requirement extraction
BOILERPLATE_HEADING_RE = re.compile(
    r"^(?:about\s+(?:us|the\s+company)|company\s+overview|who\s+we\s+are|"
    r"benefits(?:\s+&\s+perks)?|perks|what\s+we\s+offer|compensation|"
    r"equal\s+opportunity(?:\s+employer)?|eeo\s+statement|diversity(?:\s+&\s+inclusion)?)$",
    re.IGNORECASE,
)

BOILERPLATE_LINE_RE = re.compile(
    r"\b(?:equal\s+opportunity\s+employer|without\s+regard\s+to\s+race|"
    r"protected\s+veteran|disability\s+status|sexual\s+orientation|"
    r"401\s*\(?k\)?|health\s+insurance|dental\s+insurance|paid\s+time\s+off|pto\b|"
    r"founded\s+in\s+\d{4}|serving\s+.*for\s+(?:over\s+)?\d+\s+years)\b",
    re.IGNORECASE,
)

# Section heading classifiers
PREFERRED_HEADING_RE = re.compile(
    r"^(?:preferred(?:\s+qualifications|\s+skills|\s+requirements)?|"
    r"nice[- ]to[- ]have(?:\s+skills|\s+qualifications)?|"
    r"bonus(?:\s+skills|\s+points|\s+qualifications)?|"
    r"good[- ]to[- ]have|desirable(?:\s+skills)?|optional(?:\s+skills)?|"
    r"additional\s+(?:skills|qualifications)|what\s+sets\s+you\s+apart|"
    r"plus(?:es)?|preferred\s+experience)$",
    re.IGNORECASE,
)

REQUIRED_HEADING_RE = re.compile(
    r"^(?:required(?:\s+qualifications|\s+skills|\s+experience)?|"
    r"minimum\s+qualifications|basic\s+qualifications|core\s+requirements|"
    r"must[- ]have(?:\s+skills|\s+requirements)?|requirements|"
    r"essential\s+(?:skills|qualifications)|key\s+requirements|"
    r"qualifications|skills\s+required|what\s+you\s+bring|who\s+you\s+are|"
    r"technical\s+skills|skills|your\s+background)$",
    re.IGNORECASE,
)

# Inline sentence / clause cues when no section header governs the line
INLINE_PREFERRED_RE = re.compile(
    r"\b(?:nice[- ]to[- ]have|preferred|preferably|bonus|optional|"
    r"good[- ]to[- ]have|desirable|ideal(?:ly)?|"
    r"is\s+a\s+(?:big\s+)?plus|would\s+be\s+a\s+plus|considered\s+an?\s+advantage|"
    r"familiarity\s+with|exposure\s+to)\b",
    re.IGNORECASE,
)

INLINE_REQUIRED_RE = re.compile(
    r"\b(?:must[- ]have|required|mandatory|essential|"
    r"(?:strong\s+)?proficiency\s+in|expertise\s+in|"
    r"minimum\s+\d+|at\s+least\s+\d+|proven\s+experience\s+(?:in|with)|"
    r"hands-on\s+experience\s+(?:in|with)|seeking\s+.*proficient\s+in)\b",
    re.IGNORECASE,
)

# Experience years extraction patterns
EXP_RANGE_RE = re.compile(
    r"\b(?:minimum\s+(?:of\s+)?|at\s+least\s+|min\.?\s+)?"
    r"(\d{1,2})\s*(?:(?:\+|plus)|(?:-|–|—|to)\s*\d{1,2})?\s*"
    r"(?:years?|yrs?)\s*(?:of\s+)?(?:relevant\s+|professional\s+|industry\s+|software\s+|work\s+|hands-on\s+)?"
    r"(?:experience|background)?\b",
    re.IGNORECASE,
)

EXP_BOILERPLATE_GUARD_RE = re.compile(
    r"\b(?:company|founded|established|in\s+business|industry\s+leader|serving\s+clients)\b",
    re.IGNORECASE,
)

# Education patterns -> canonical label
EDUCATION_PATTERNS = [
    (re.compile(r"\b(?:b\.?tech|b\.?e\.?|b\.?s\.?|b\.?sc|b\.?a\.?|bachelor'?s?(?:\s+degree)?)\b", re.IGNORECASE), "Bachelor's Degree"),
    (re.compile(r"\b(?:m\.?tech|m\.?s\.?|m\.?sc|mba|master'?s?(?:\s+degree)?)\b", re.IGNORECASE), "Master's Degree"),
    (re.compile(r"\b(?:ph\.?d\.?|doctorate)\b", re.IGNORECASE), "Ph.D. / Doctorate"),
    (re.compile(r"\b(?:associate'?s?\s+degree|diploma)\b", re.IGNORECASE), "Associate's Degree / Diploma"),
]

EDUCATION_FIELD_RE = re.compile(
    r"\b(?:Computer\s+Science|Software\s+Engineering|Computer\s+Engineering|"
    r"Information\s+Technology|Data\s+Science|Mathematics|Statistics|"
    r"Electrical\s+Engineering|STEM|related\s+(?:technical\s+)?field)\b",
    re.IGNORECASE,
)

# Seniority patterns
SENIORITY_PATTERNS = [
    (re.compile(r"\b(?:principal|staff\s+engineer|distinguished|architect)\b", re.IGNORECASE), "Principal / Architect"),
    (re.compile(r"\b(?:tech\s+lead|team\s+lead|engineering\s+manager|lead\s+(?:developer|engineer|scientist))\b", re.IGNORECASE), "Lead / Manager"),
    (re.compile(r"\b(?:senior|sr\.?)\b", re.IGNORECASE), "Senior"),
    (re.compile(r"\b(?:mid[- ]level|intermediate)\b", re.IGNORECASE), "Mid-Level"),
    (re.compile(r"\b(?:intern(?:ship)?|entry[- ]level|junior|jr\.?|fresher|new\s+grad(?:uate)?|graduate\s+engineer)\b", re.IGNORECASE), "Entry-Level / Junior"),
]


def _extract_skills_from_fragment(text: str) -> List[str]:
    """Extract canonical skills from a JD line or clause."""
    if not text or not text.strip():
        return []
    from analyzer.job_matcher import JOB_SKILLS, SKILL_ALIASES

    text_lower = text.lower()
    found: Set[str] = set()

    for skill in JOB_SKILLS:
        pattern = r"(?<![\w#+])" + re.escape(skill.lower()) + r"(?![\w#+])"
        if re.search(pattern, text_lower):
            found.add(skill)

    for alias, canonical_name in SKILL_ALIASES.items():
        pattern = r"(?<![\w#+])" + re.escape(alias) + r"(?![\w#+])"
        if re.search(pattern, text_lower):
            found.add(canonical_name)

    return sorted(found, key=lambda s: s.lower())


def _clean_heading_candidate(line: str) -> str:
    cleaned = re.sub(r"^[\s#*\-•▪●◦■~_:]+|[\s*#\-~_:]+$", "", line).strip()
    return re.sub(r"\s+", " ", cleaned)


def _split_inline_clauses(line: str) -> List[str]:
    """Split a line on sentence boundaries or semicolon/colon clauses when mixing must/preferred cues."""
    # Split on sentence end ('. ') or ';' so inline "Python required. Docker is a plus." separates cleanly
    parts = re.split(r"(?<=[.;])\s+", line.strip())
    return [p.strip() for p in parts if p.strip()]


def _extract_min_experience_years(lines: List[str], section_tags: List[str]) -> Optional[int]:
    """Extract minimum required years of experience, ignoring preferred/company boilerplate."""
    req_years: List[int] = []
    other_years: List[int] = []

    for line, sec_tag in zip(lines, section_tags):
        if sec_tag == "boilerplate" or BOILERPLATE_LINE_RE.search(line) or EXP_BOILERPLATE_GUARD_RE.search(line):
            continue
        if not re.search(r"\b(?:years?|yrs?)\b", line, re.IGNORECASE):
            continue

        is_pref_line = sec_tag == "preferred" or bool(INLINE_PREFERRED_RE.search(line))
        for m in EXP_RANGE_RE.finditer(line):
            # Ensure matched phrase mentions experience, years with tool/role, not unrelated ages/terms
            snippet = line[max(0, m.start() - 25):min(len(line), m.end() + 30)]
            if re.search(r"\b(?:experience|exp|working|developing|building|engineering|in\s+[A-Za-z]|with\s+[A-Za-z])\b", snippet, re.IGNORECASE) or sec_tag == "required":
                val = int(m.group(1))
                if 0 <= val <= 25:
                    if is_pref_line:
                        other_years.append(val)
                    else:
                        req_years.append(val)

    if req_years:
        return min(req_years)
    if other_years:
        return min(other_years)

    # Check entry-level / fresher markers when no explicit year count was found
    joined = " ".join(l for l, s in zip(lines, section_tags) if s != "boilerplate")
    if re.search(r"\b(?:entry[- ]level|fresher|new\s+grad|0\s*[-–]\s*\d+\s*years?)\b", joined, re.IGNORECASE):
        return 0
    return None


def _extract_education_requirements(lines: List[str], section_tags: List[str]) -> List[str]:
    """Extract normalized education requirements (degree level + field of study)."""
    found: List[str] = []
    seen: Set[str] = set()

    for line, sec_tag in zip(lines, section_tags):
        if sec_tag == "boilerplate" or BOILERPLATE_LINE_RE.search(line):
            continue
        matched_degrees = [label for pat, label in EDUCATION_PATTERNS if pat.search(line)]
        if not matched_degrees:
            continue

        fields = [m.group(0).strip() for m in EDUCATION_FIELD_RE.finditer(line)]
        suffix = " (Preferred)" if (sec_tag == "preferred" or INLINE_PREFERRED_RE.search(line)) else ""

        for deg in matched_degrees:
            entry = f"{deg} in {fields[0]}" if fields else deg
            full_entry = entry + suffix
            if full_entry.lower() not in seen:
                seen.add(full_entry.lower())
                found.append(full_entry)

    return found


def _infer_seniority_level(text: str, min_years: Optional[int]) -> str:
    """Infer target role seniority level from job title/requirements and experience years."""
    head_lines = "\n".join(text.splitlines()[:5])
    for pattern, label in SENIORITY_PATTERNS:
        if pattern.search(head_lines):
            return label

    for pattern, label in SENIORITY_PATTERNS:
        if pattern.search(text):
            return label

    if min_years is not None:
        if min_years >= 5:
            return "Senior"
        if min_years >= 2:
            return "Mid-Level"
        return "Entry-Level / Junior"

    return "Unspecified"


def parse_job_description(jd_text: Optional[str]) -> Dict[str, Any]:
    """Parse raw job description text into structured must-have vs nice-to-have requirements.

    Returns:
        Dictionary containing:
        - required_skills: sorted list of canonical must-have skills
        - preferred_skills: sorted list of canonical nice-to-have skills
        - all_skills: sorted union of required_skills and preferred_skills
        - min_experience_years: int or None
        - education_requirements: list of degree requirement strings
        - seniority_level: inferred seniority classification
        - has_explicit_distinction: bool indicating whether preferred/must-have cues were found
    """
    raw = (jd_text or "").strip()
    if not raw:
        return {
            "required_skills": [],
            "preferred_skills": [],
            "all_skills": [],
            "min_experience_years": None,
            "education_requirements": [],
            "seniority_level": "Unspecified",
            "has_explicit_distinction": False,
        }

    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    section_tags: List[str] = []
    current_section = "required"  # default baseline for unlabeled JD sections

    required_set: Set[str] = set()
    preferred_set: Set[str] = set()
    saw_explicit_preferred = False

    for line in lines:
        heading_clean = _clean_heading_candidate(line)
        # Check if line is a short standalone section heading
        if 2 <= len(heading_clean) <= 45 and not heading_clean.endswith("."):
            if BOILERPLATE_HEADING_RE.match(heading_clean):
                current_section = "boilerplate"
                section_tags.append(current_section)
                continue
            if PREFERRED_HEADING_RE.match(heading_clean):
                current_section = "preferred"
                saw_explicit_preferred = True
                section_tags.append(current_section)
                continue
            if REQUIRED_HEADING_RE.match(heading_clean):
                current_section = "required"
                section_tags.append(current_section)
                continue

        # Handle inline prefix headings like "Nice to have: Docker, Kubernetes" or "Required: Python, SQL"
        prefix_match = re.match(r"^([A-Za-z \-]{3,35})\s*:\s*(.+)$", line)
        if prefix_match:
            prefix_label = _clean_heading_candidate(prefix_match.group(1))
            rest_text = prefix_match.group(2)
            if BOILERPLATE_HEADING_RE.match(prefix_label):
                section_tags.append("boilerplate")
                continue
            if PREFERRED_HEADING_RE.match(prefix_label):
                saw_explicit_preferred = True
                section_tags.append("preferred")
                preferred_set.update(_extract_skills_from_fragment(rest_text))
                continue
            if REQUIRED_HEADING_RE.match(prefix_label):
                section_tags.append("required")
                required_set.update(_extract_skills_from_fragment(rest_text))
                continue

        if current_section == "boilerplate" or BOILERPLATE_LINE_RE.search(line):
            section_tags.append("boilerplate")
            continue

        section_tags.append(current_section)

        # Evaluate clauses within the line for inline preferred vs required cues
        for clause in _split_inline_clauses(line):
            clause_skills = _extract_skills_from_fragment(clause)
            if not clause_skills:
                continue

            has_pref_cue = bool(INLINE_PREFERRED_RE.search(clause))
            has_req_cue = bool(INLINE_REQUIRED_RE.search(clause))

            if has_pref_cue and not has_req_cue:
                saw_explicit_preferred = True
                preferred_set.update(clause_skills)
            elif current_section == "preferred" and not has_req_cue:
                preferred_set.update(clause_skills)
            else:
                required_set.update(clause_skills)

    # Required skills always take precedence over preferred duplicates
    preferred_only = preferred_set - required_set

    required_skills = sorted(required_set, key=lambda s: s.lower())
    preferred_skills = sorted(preferred_only, key=lambda s: s.lower())
    all_skills = sorted(required_set | preferred_only, key=lambda s: s.lower())

    min_experience_years = _extract_min_experience_years(lines, section_tags)
    education_requirements = _extract_education_requirements(lines, section_tags)
    non_boilerplate_text = "\n".join(
        l for l, tag in zip(lines, section_tags) if tag != "boilerplate"
    )
    seniority_level = _infer_seniority_level(non_boilerplate_text or raw, min_experience_years)

    return {
        "required_skills": required_skills,
        "preferred_skills": preferred_skills,
        "all_skills": all_skills,
        "min_experience_years": min_experience_years,
        "education_requirements": education_requirements,
        "seniority_level": seniority_level,
        "has_explicit_distinction": saw_explicit_preferred,
    }
