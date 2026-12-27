"""Structured Job Description Requirement Extractor (Issue #142).

Parses raw, unstructured job descriptions into clean structured fields:
- required_skills (Must-Have)
- preferred_skills (Nice-to-Have)
- optional_skills and unclear_skills
- min_experience_years
- education_requirements
- seniority_level

Filters out company EEO/benefits boilerplate and handles varied formatting
(sectioned lists, inline sentences, bulleted lists, and mixed prose).
"""

from __future__ import annotations

import re
from typing import Any

from analyzer.skills_extractor import extract_skills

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
    r"good[- ]to[- ]have|desirable(?:\s+skills)?|"
    r"additional\s+(?:skills|qualifications)|what\s+sets\s+you\s+apart|"
    r"plus(?:es)?|preferred\s+experience)$",
    re.IGNORECASE,
)

REQUIRED_HEADING_RE = re.compile(
    r"^(?:required(?:\s+qualifications|\s+skills|\s+experience)?|"
    r"minimum\s+qualifications|basic\s+qualifications|core\s+requirements|"
    r"must[- ]have(?:\s+skills|\s+requirements)?|requirements|"
    r"essential\s+(?:skills|qualifications)|key\s+requirements|"
    r"skills\s+required|mandatory(?:\s+skills)?|must[- ]haves?)$",
    re.IGNORECASE,
)

# Inline sentence / clause cues when no section header governs the line
INLINE_PREFERRED_RE = re.compile(
    r"\b(?:nice[- ]to[- ]have|preferred|preferably|bonus|"
    r"good[- ]to[- ]have|desirable|ideal(?:ly)?|"
    r"is\s+a\s+(?:big\s+)?plus|would\s+be\s+a\s+plus|considered\s+an?\s+advantage|"
    r"familiarity\s+with|exposure\s+to)\b",
    re.IGNORECASE,
)

INLINE_REQUIRED_RE = re.compile(
    r"\b(?:must(?:[- ]have)?|required|mandatory|essential|requires?|needs?|requirements?)\b",
    re.IGNORECASE,
)
OPTIONAL_RE = re.compile(
    r"\b(?:optional|not\s+(?:strictly\s+)?required|not\s+mandatory)\b", re.IGNORECASE
)
NEUTRAL_HEADING_RE = re.compile(
    r"^(?:technical skills|skills|qualifications|responsibilities|tech stack|"
    r"your background|what you bring|who you are|tools|role description)$",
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
    (
        re.compile(
            r"\b(?:b\.?tech|b\.?e\.?|b\.?s\.?|b\.?sc|b\.?a\.?|bachelor'?s?(?:\s+degree)?)\b",
            re.IGNORECASE,
        ),
        "Bachelor's Degree",
    ),
    (
        re.compile(r"\b(?:m\.?tech|m\.?s\.?|m\.?sc|mba|master'?s?(?:\s+degree)?)\b", re.IGNORECASE),
        "Master's Degree",
    ),
    (re.compile(r"\b(?:ph\.?d\.?|doctorate)\b", re.IGNORECASE), "Ph.D. / Doctorate"),
    (
        re.compile(r"\b(?:associate'?s?\s+degree|diploma)\b", re.IGNORECASE),
        "Associate's Degree / Diploma",
    ),
]

EDUCATION_FIELD_RE = re.compile(
    r"\b(?:Computer\s+Science|Software\s+Engineering|Computer\s+Engineering|"
    r"Information\s+Technology|Data\s+Science|Mathematics|Statistics|"
    r"Electrical\s+Engineering|STEM|related\s+(?:technical\s+)?field)\b",
    re.IGNORECASE,
)

# Seniority patterns
SENIORITY_PATTERNS = [
    (
        re.compile(r"\b(?:principal|staff\s+engineer|distinguished|architect)\b", re.IGNORECASE),
        "Principal / Architect",
    ),
    (
        re.compile(
            r"\b(?:tech\s+lead|team\s+lead|engineering\s+manager|lead\s+(?:developer|engineer|scientist))\b",
            re.IGNORECASE,
        ),
        "Lead / Manager",
    ),
    (re.compile(r"\b(?:senior|sr\.?)\b", re.IGNORECASE), "Senior"),
    (re.compile(r"\b(?:mid[- ]level|intermediate)\b", re.IGNORECASE), "Mid-Level"),
    (
        re.compile(
            r"\b(?:intern(?:ship)?|entry[- ]level|junior|jr\.?|fresher|new\s+grad(?:uate)?|graduate\s+engineer)\b",
            re.IGNORECASE,
        ),
        "Entry-Level / Junior",
    ),
]


def _clean_heading_candidate(line: str) -> str:
    cleaned = re.sub(r"^[\s#*\-•▪●◦■~_:]+|[\s*#\-~_:]+$", "", line).strip()
    return re.sub(r"\s+", " ", cleaned)


def _heading_level(label):
    if BOILERPLATE_HEADING_RE.fullmatch(label):
        return "boilerplate"
    if re.fullmatch(r"optional(?: skills| requirements| qualifications)?", label, re.IGNORECASE):
        return "optional"
    if PREFERRED_HEADING_RE.fullmatch(label):
        return "preferred"
    if REQUIRED_HEADING_RE.fullmatch(label):
        return "required"
    if NEUTRAL_HEADING_RE.fullmatch(label):
        return "unclear"
    return None


_CLAUSE_BOUNDARY = re.compile(r",\s*|\s+(?:but|while|and)\s+", re.IGNORECASE)
_CUE = re.compile(
    r"\b(?:required|preferred|optional|nice[- ]to[- ]have|must[- ]have|mandatory|essential)\b",
    re.IGNORECASE,
)


def _clauses(sentence):
    """Split label changes without breaking lists such as 'Excel and SQL are required'."""
    start = 0
    for boundary in _CLAUSE_BOUNDARY.finditer(sentence):
        tail = sentence[boundary.end() : boundary.end() + 80]
        cue = _CUE.search(tail)
        if not cue:
            continue
        before = tail[: cue.start()]
        if re.search(r"[,;:]|\b(?:and|but|while)\b", before, re.IGNORECASE):
            continue
        if (
            not before
            or before.rstrip().endswith("(")
            or _CUE.search(sentence, start, boundary.start())
        ):
            yield sentence[start : boundary.start()]
            start = boundary.end()
    yield sentence[start:]


def _mentions(line, section):
    """Scope inline labels to their clause, keeping comma-separated lists together."""
    for sentence in re.split(r";|(?<=[.!?])\s+", line):
        level = section
        for clause in _clauses(sentence):
            label, colon, content = clause.partition(":")
            prefix = _heading_level(_clean_heading_candidate(label)) if colon else None
            if prefix:
                level = prefix
                clause = content
            if level == "boilerplate":
                continue
            if OPTIONAL_RE.search(clause):
                kind = "optional"
                clause = OPTIONAL_RE.sub(" ", clause)
            elif INLINE_PREFERRED_RE.search(clause):
                kind = "preferred"
                clause = INLINE_PREFERRED_RE.sub(" ", clause)
            elif INLINE_REQUIRED_RE.search(clause):
                kind = "required"
                clause = INLINE_REQUIRED_RE.sub(" ", clause)
            else:
                kind = level
            # Remove linking verbs so context-sensitive terms like Excel remain list items.
            clause = re.sub(r"\(\s*\)", "", clause)
            fragment = re.sub(r"\s+(?:is|are)\s*(?=[.,;!)]|$)", "", clause, flags=re.IGNORECASE)
            yield kind, extract_skills(fragment.strip())


def _extract_min_experience_years(lines: list[str], section_tags: list[str]) -> int | None:
    """Extract minimum required years of experience, ignoring preferred/company boilerplate."""
    req_years: list[int] = []
    other_years: list[int] = []

    for line, sec_tag in zip(lines, section_tags):
        if (
            sec_tag == "boilerplate"
            or BOILERPLATE_LINE_RE.search(line)
            or EXP_BOILERPLATE_GUARD_RE.search(line)
        ):
            continue
        if not re.search(r"\b(?:years?|yrs?)\b", line, re.IGNORECASE):
            continue

        is_pref_line = sec_tag == "preferred" or bool(INLINE_PREFERRED_RE.search(line))
        for m in EXP_RANGE_RE.finditer(line):
            # Ensure matched phrase mentions experience, years with tool/role, not unrelated ages/terms
            snippet = line[max(0, m.start() - 25) : min(len(line), m.end() + 30)]
            if (
                re.search(
                    r"\b(?:experience|exp|working|developing|building|engineering|in\s+[A-Za-z]|with\s+[A-Za-z])\b",
                    snippet,
                    re.IGNORECASE,
                )
                or sec_tag == "required"
            ):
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
    if re.search(
        r"\b(?:entry[- ]level|fresher|new\s+grad|0\s*[-–]\s*\d+\s*years?)\b", joined, re.IGNORECASE
    ):
        return 0
    return None


def _extract_education_requirements(lines: list[str], section_tags: list[str]) -> list[str]:
    """Extract normalized education requirements (degree level + field of study)."""
    found: list[str] = []
    seen: set[str] = set()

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


def _infer_seniority_level(text: str, min_years: int | None) -> str:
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


def parse_job_description(jd_text: str | None) -> dict[str, Any]:
    """Group canonical skills by explicit cues. Unlabelled mentions remain unclear."""
    raw = (jd_text or "").strip()
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    section_tags = []
    current_section = "unclear"
    groups = {name: set() for name in ("required", "preferred", "optional", "unclear")}
    for line in lines:
        heading = _heading_level(_clean_heading_candidate(line))
        if not heading and line.endswith(":"):
            heading = "unclear"
        if heading:
            current_section = heading
            section_tags.append(heading)
            continue
        label, colon, _ = line.partition(":")
        prefix = _heading_level(_clean_heading_candidate(label)) if colon else None
        tag = prefix or current_section
        if BOILERPLATE_LINE_RE.search(line):
            tag = "boilerplate"
        section_tags.append(tag)
        if tag == "boilerplate":
            continue
        for level, skills in _mentions(line, current_section):
            groups[level].update(skills)

    # A repeated alias contributes to one category only, with explicit requirements first.
    seen = set()
    classified = {}
    for level, skills in groups.items():
        classified[level + "_skills"] = sorted(skills - seen, key=str.casefold)
        seen.update(skills)

    min_experience_years = _extract_min_experience_years(lines, section_tags)
    education_requirements = _extract_education_requirements(lines, section_tags)
    non_boilerplate_text = "\n".join(l for l, tag in zip(lines, section_tags) if tag != "boilerplate")
    seniority_level = _infer_seniority_level(non_boilerplate_text or raw, min_experience_years)

    return {
        **classified,
        "all_skills": sorted(seen, key=str.casefold),
        "min_experience_years": min_experience_years,
        "education_requirements": education_requirements,
        "seniority_level": seniority_level,
        "has_explicit_distinction": any(groups[key] for key in ("required", "preferred", "optional")),
    }
