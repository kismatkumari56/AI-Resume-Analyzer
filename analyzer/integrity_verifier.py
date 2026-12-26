"""Skill Substantiation Cross-Checker & Claim Consistency Auditor (Issue #162).

Performs three offline-safe integrity audits on candidate resumes:
1. Skill Substantiation: Cross-references skills claimed in the Skills section
   against contextual usage in Work Experience, Projects, and Internships.
2. Portfolio & Profile Link Audit: Validates GitHub, LinkedIn, Kaggle, and web
   URL syntax/handle completeness deterministically offline.
3. Technology Timeline Sanity: Flags chronological anachronisms where claimed years
   or start dates precede a technology's public release year.
"""

from datetime import date
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from analyzer.section_detector import extract_sections
from analyzer.skills_extractor import _SKILL_PATTERNS, extract_skills

# Initial public release years for chronological sanity checks
TECHNOLOGY_RELEASE_YEARS: Dict[str, int] = {
    "Python": 1991,
    "Java": 1995,
    "JavaScript": 1995,
    "C++": 1985,
    "Django": 2005,
    "AWS": 2006,
    "Scikit-Learn": 2007,
    "Pandas": 2008,
    "Go": 2009,
    "Node.js": 2009,
    "Flask": 2010,
    "Rust": 2010,
    "Angular": 2010,
    "TypeScript": 2012,
    "Docker": 2013,
    "React": 2013,
    "Kubernetes": 2014,
    "Swift": 2014,
    "Vue": 2014,
    "Terraform": 2014,
    "TensorFlow": 2015,
    "Keras": 2015,
    "GraphQL": 2015,
    "PyTorch": 2016,
    "Next.js": 2016,
    "Tailwind CSS": 2017,
    "FastAPI": 2018,
}

URL_CANDIDATE_RE = re.compile(
    r"(?:https?:/{1,2}[^\s|,;)\]>]+|htp://[^\s|,;)\]>]+|"
    r"\b(?:www\.)?(?:github\.com|linkedin\.com|kaggle\.com|gitlab\.com|bitbucket\.org)"
    r"(?:/[^\s|,;)\]>]*)?)",
    re.IGNORECASE,
)

PLACEHOLDER_HANDLES = {
    "username", "your-username", "yourusername", "your-name", "yourname",
    "handle", "profile", "example", "test", "user", "placeholder", "none", "n/a",
}

PLACEHOLDER_HOSTS = {
    "example.com", "example.org", "yourwebsite.com", "yoursite.com", "localhost",
}

YEARS_CLAIMED_RE = re.compile(
    r"\b(\d{1,2})\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience\s+(?:in|with)|in|with|using)?\b",
    re.IGNORECASE,
)
TECH_YEARS_PAREN_RE = re.compile(
    r"([A-Za-z0-9.#+\- ]{2,25}?)\s*\(\s*(\d{1,2})\+?\s*(?:years?|yrs?)\s*\)",
    re.IGNORECASE,
)
YEAR_RANGE_RE = re.compile(r"\b(19\d{2}|20\d{2})\s*[-–—]\s*(?:19\d{2}|20\d{2}|present|current)\b", re.IGNORECASE)

_SKILL_PATTERN_MAP = {skill: patterns for skill, patterns in _SKILL_PATTERNS}


def verify_skill_substantiation(
    resume_text: Optional[str],
    resume_sections: Optional[Dict[str, str]] = None,
    found_skills: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Cross-reference claimed skills against Work Experience, Projects, and Internships."""
    raw = (resume_text or "").strip()
    if not raw:
        return {
            "total_claimed": 0,
            "substantiated_count": 0,
            "unsubstantiated_count": 0,
            "substantiation_rate": 0,
            "substantiated_skills": [],
            "unsubstantiated_skills": [],
        }

    raw_sections = resume_sections if resume_sections is not None else extract_sections(raw)
    sections = {str(k).strip().lower(): v for k, v in raw_sections.items()}
    skills_section_text = (sections.get("skills") or sections.get("technical skills") or "").strip()
    claimed_skills = (
        extract_skills(skills_section_text)
        if skills_section_text
        else (list(found_skills) if found_skills is not None else extract_skills(raw))
    )

    evidence_sources = [
        ("Work Experience", sections.get("experience") or sections.get("work experience") or ""),
        ("Projects", sections.get("projects") or sections.get("project") or ""),
        ("Internships", sections.get("internships") or sections.get("internship") or ""),
        ("Publications", sections.get("publications") or ""),
        ("Achievements", sections.get("achievements") or sections.get("certifications") or ""),
    ]

    # Pre-split evidence lines by section
    section_lines: List[Tuple[str, str]] = []
    for label, sec_text in evidence_sources:
        for line in (sec_text or "").splitlines():
            clean = line.strip("•▪●◦■-* \t")
            if len(clean) >= 8:
                section_lines.append((label, clean))

    substantiated: List[Dict[str, Any]] = []
    unsubstantiated: List[Dict[str, str]] = []

    for skill in claimed_skills:
        patterns = _SKILL_PATTERN_MAP.get(skill, [re.compile(r"\b" + re.escape(skill) + r"\b", re.IGNORECASE)])
        evidence_hits: List[Dict[str, str]] = []

        for sec_label, line in section_lines:
            if any(pat.search(line) for pat in patterns):
                evidence_hits.append({
                    "section": sec_label,
                    "snippet": line[:140],
                })

        if evidence_hits:
            substantiated.append({
                "skill": skill,
                "evidence_count": len(evidence_hits),
                "evidence": evidence_hits[:3],
            })
        else:
            unsubstantiated.append({
                "skill": skill,
                "reason": "Listed in Skills without supporting usage in Work Experience, Projects, or Internships.",
            })

    total = len(claimed_skills)
    rate = round((len(substantiated) / total) * 100) if total > 0 else 0

    return {
        "total_claimed": total,
        "substantiated_count": len(substantiated),
        "unsubstantiated_count": len(unsubstantiated),
        "substantiation_rate": rate,
        "substantiated_skills": substantiated,
        "unsubstantiated_skills": unsubstantiated,
    }


def validate_portfolio_links(resume_text: Optional[str]) -> Dict[str, Any]:
    """Validate portfolio and social profile URLs offline for syntax and handle completeness."""
    raw = (resume_text or "").strip()
    if not raw:
        return {"total_links": 0, "valid_count": 0, "flagged_count": 0, "links": [], "issues": []}

    raw_matches = URL_CANDIDATE_RE.findall(raw)
    seen: Set[str] = set()
    links: List[Dict[str, Any]] = []
    issues: List[str] = []

    for token in raw_matches:
        url_str = token.strip().rstrip(".,;:")
        key = url_str.lower()
        if key in seen:
            continue
        seen.add(key)

        lower = url_str.lower()
        issue_msg: Optional[str] = None
        status = "valid"

        # Detect malformed scheme (e.g. "htp://" or "https:/example.com")
        if lower.startswith("htp://") or re.match(r"^https?:/[^/]", lower):
            status = "invalid"
            issue_msg = f"Malformed URL scheme in '{url_str}'."
            links.append({"url": url_str, "platform": "Web Link", "status": status, "issue": issue_msg})
            issues.append(issue_msg)
            continue

        normalized = url_str if re.match(r"^https?://", lower) else f"https://{url_str}"
        parsed = urlparse(normalized)
        host = (parsed.netloc or "").lower().lstrip("www.")
        path = parsed.path or ""

        if "github.com" in host:
            platform = "GitHub"
            segs = [s for s in path.split("/") if s]
            if "//" in path:
                status = "invalid"
                issue_msg = f"Malformed double slash in GitHub URL '{url_str}'."
            elif not segs:
                status = "invalid"
                issue_msg = f"Incomplete GitHub URL '{url_str}' (missing username handle)."
            elif segs[0].lower() in PLACEHOLDER_HANDLES or "<" in segs[0] or ">" in segs[0]:
                status = "warning"
                issue_msg = f"Placeholder GitHub handle detected in '{url_str}'."
            elif not re.match(r"^[A-Za-z0-9](?:[A-Za-z0-9\-]{0,37}[A-Za-z0-9])?$", segs[0]):
                status = "invalid"
                issue_msg = f"Invalid GitHub username format '{segs[0]}' in '{url_str}'."

        elif "linkedin.com" in host:
            platform = "LinkedIn"
            segs = [s for s in path.split("/") if s]
            if len(segs) < 2 or segs[0].lower() not in ("in", "pub", "company"):
                status = "invalid"
                issue_msg = f"Incomplete or non-canonical LinkedIn URL '{url_str}' (expected linkedin.com/in/<handle>)."
            elif segs[1].lower() in PLACEHOLDER_HANDLES or "<" in segs[1] or ">" in segs[1]:
                status = "warning"
                issue_msg = f"Placeholder LinkedIn handle detected in '{url_str}'."
            elif len(segs[1]) < 3:
                status = "warning"
                issue_msg = f"Unusually short LinkedIn profile slug in '{url_str}'."

        elif "kaggle.com" in host or "gitlab.com" in host:
            platform = "Kaggle" if "kaggle.com" in host else "GitLab"
            segs = [s for s in path.split("/") if s]
            if not segs or segs[0].lower() in PLACEHOLDER_HANDLES:
                status = "invalid"
                issue_msg = f"Incomplete or placeholder {platform} link '{url_str}'."

        else:
            platform = "Portfolio / Web"
            if host in PLACEHOLDER_HOSTS or "." not in host:
                status = "warning"
                issue_msg = f"Unverifiable or placeholder web domain in '{url_str}'."

        links.append({
            "url": url_str,
            "platform": platform,
            "status": status,
            "issue": issue_msg,
        })
        if issue_msg:
            issues.append(issue_msg)

    valid_count = sum(1 for l in links if l["status"] == "valid")
    flagged_count = len(links) - valid_count

    return {
        "total_links": len(links),
        "valid_count": valid_count,
        "flagged_count": flagged_count,
        "links": links,
        "issues": issues,
    }


def check_technology_timeline_claims(
    resume_text: Optional[str],
    reference_year: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Detect implausible years-of-experience or date claims relative to technology release years."""
    raw = (resume_text or "").strip()
    if not raw:
        return []

    ref_year = reference_year if reference_year is not None else date.today().year
    findings: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()

    active_start_year: Optional[int] = None

    for line in raw.splitlines():
        line_clean = line.strip()
        if not line_clean:
            active_start_year = None
            continue

        # Update active block start year when a role/project line includes a year range
        line_ranges = [int(m.group(1)) for m in YEAR_RANGE_RE.finditer(line_clean)]
        if line_ranges:
            active_start_year = min(line_ranges)

        # 1. Parenthetical claims like "FastAPI (10 years)"
        for tech_raw, yrs_str in TECH_YEARS_PAREN_RE.findall(line_clean):
            matched_tech = next(
                (t for t in TECHNOLOGY_RELEASE_YEARS if t.lower() == tech_raw.strip().lower()),
                None,
            )
            if matched_tech:
                yrs = int(yrs_str)
                max_age = max(0, ref_year - TECHNOLOGY_RELEASE_YEARS[matched_tech])
                if yrs > max_age:
                    key = (matched_tech, f"yrs:{yrs}")
                    if key not in seen:
                        seen.add(key)
                        findings.append({
                            "technology": matched_tech,
                            "release_year": TECHNOLOGY_RELEASE_YEARS[matched_tech],
                            "claimed": f"{yrs} years",
                            "message": (
                                f"Claimed {yrs} years of {matched_tech}, which was first released in "
                                f"{TECHNOLOGY_RELEASE_YEARS[matched_tech]} (max ~{max_age} years as of {ref_year})."
                            ),
                        })

        # 2. Inline clause claims & date-range start years
        for tech, rel_year in TECHNOLOGY_RELEASE_YEARS.items():
            patterns = _SKILL_PATTERN_MAP.get(tech, [re.compile(r"\b" + re.escape(tech) + r"\b", re.IGNORECASE)])
            tech_match = None
            for pat in patterns:
                tech_match = pat.search(line_clean)
                if tech_match:
                    break
            if not tech_match:
                continue

            max_age = max(0, ref_year - rel_year)

            # Check "<N>+ years ... <Tech>" within a narrow 35-char window before/after the technology
            for yr_m in YEARS_CLAIMED_RE.finditer(line_clean):
                if abs(yr_m.start() - tech_match.start()) <= 45:
                    yrs = int(yr_m.group(1))
                    if yrs > max_age:
                        key = (tech, f"yrs:{yrs}")
                        if key not in seen:
                            seen.add(key)
                            findings.append({
                                "technology": tech,
                                "release_year": rel_year,
                                "claimed": f"{yrs} years",
                                "message": (
                                    f"Claimed {yrs} years with {tech}, which was initially released in "
                                    f"{rel_year} (max ~{max_age} years as of {ref_year})."
                                ),
                            })

            # Check explicit year range on the same line or enclosing role header starting before technology release
            candidate_start_years = list(line_ranges)
            if not candidate_start_years and active_start_year is not None:
                candidate_start_years.append(active_start_year)

            for start_yr in candidate_start_years:
                if start_yr < rel_year:
                    key = (tech, f"start:{start_yr}")
                    if key not in seen:
                        seen.add(key)
                        findings.append({
                            "technology": tech,
                            "release_year": rel_year,
                            "claimed": f"Start year {start_yr}",
                            "message": (
                                f"Line associates {tech} (released {rel_year}) with a period starting in {start_yr}."
                            ),
                        })

    return findings


def verify_resume_integrity(
    resume_text: Optional[str],
    resume_sections: Optional[Dict[str, str]] = None,
    found_skills: Optional[List[str]] = None,
    reference_year: Optional[int] = None,
) -> Dict[str, Any]:
    """Run full skill substantiation, link syntax audit, and timeline consistency verification."""
    raw = (resume_text or "").strip()
    if not raw:
        return {
            "integrity_score": 0,
            "integrity_status": "No Content",
            "substantiation": verify_skill_substantiation(""),
            "links": validate_portfolio_links(""),
            "timeline_anachronisms": [],
            "recommendations": ["Upload a resume with skills, projects, and portfolio links to verify."],
        }

    substantiation = verify_skill_substantiation(
        raw,
        resume_sections=resume_sections,
        found_skills=found_skills,
    )
    links = validate_portfolio_links(raw)
    anachronisms = check_technology_timeline_claims(raw, reference_year=reference_year)

    # Calculate 0-100 Integrity Score:
    # 60 pts: Skill Substantiation Rate
    # 20 pts: Link Validity (full 20 if >=1 link and 0 flagged, 15 if no links, penalized on broken links)
    # 20 pts: Timeline Plausibility (-10 per anachronism)
    sub_score = round((substantiation["substantiation_rate"] / 100) * 60) if substantiation["total_claimed"] > 0 else 40
    if links["total_links"] == 0:
        link_score = 15
    else:
        link_score = max(0, 20 - links["flagged_count"] * 10)
    timeline_score = max(0, 20 - len(anachronisms) * 10)

    integrity_score = min(100, sub_score + link_score + timeline_score)

    recommendations: List[str] = []
    if substantiation["unsubstantiated_skills"]:
        unsub_names = [u["skill"] for u in substantiation["unsubstantiated_skills"][:5]]
        recommendations.append(
            f"Add project or work-experience bullets demonstrating practical usage of: {', '.join(unsub_names)}."
        )
    if links["issues"]:
        recommendations.extend(links["issues"])
    if anachronisms:
        recommendations.extend(item["message"] for item in anachronisms)
    if not recommendations:
        recommendations.append(
            "Strong claim consistency! Your listed skills are backed by experience/project evidence with valid links and plausible timelines."
        )

    if anachronisms or links["flagged_count"] > 0 or substantiation["substantiation_rate"] < 50:
        status = "Review Recommended"
    elif substantiation["unsubstantiated_count"] > 0:
        status = "Minor Unsubstantiated Claims"
    else:
        status = "Verified & Well-Substantiated"

    return {
        "integrity_score": integrity_score,
        "integrity_status": status,
        "substantiation": substantiation,
        "links": links,
        "timeline_anachronisms": anachronisms,
        "recommendations": list(dict.fromkeys(recommendations)),
    }
