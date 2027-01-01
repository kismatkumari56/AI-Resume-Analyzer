"""Offline Skill-to-Evidence Grounding & Portfolio Claim Auditor (Issue #134).

Cross-references every detected skill against evidence sections
(`experience`, `projects`, `certifications`), classifies skills as
Evidence-Backed vs. Unverified/Orphan Claims, audits extracted links for
placeholder URLs / insecure HTTP / unlinked project claims, and computes
a deterministic Claim Grounding Score (0-100%).

100% offline and deterministic; zero external network calls or paid APIs.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set
from urllib.parse import urlparse

SKILL_ALIASES: Dict[str, List[str]] = {
    "javascript": ["js", "ecmascript", "es6"],
    "typescript": ["ts"],
    "python": ["py", "python3"],
    "kubernetes": ["k8s"],
    "postgresql": ["postgres", "psql"],
    "mongodb": ["mongo"],
    "node.js": ["nodejs", "node"],
    "react": ["reactjs", "react.js"],
    "vue": ["vuejs", "vue.js"],
    "next.js": ["nextjs"],
    "amazon web services": ["aws"],
    "google cloud platform": ["gcp", "google cloud"],
    "continuous integration": ["ci/cd", "cicd"],
    "machine learning": ["ml"],
    "natural language processing": ["nlp"],
    "deep learning": ["dl"],
    "c++": ["cpp"],
    "c#": ["csharp", "c-sharp"],
    ".net": ["dotnet", "asp.net"],
    "docker": ["containerized", "dockerfile"],
    "scikit-learn": ["sklearn"],
    "mysql": ["my-sql"],
}

PLACEHOLDER_HOSTS: Set[str] = {
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "example.com",
    "example.org",
    "example.net",
    "test.com",
    "yoursite.com",
    "yourwebsite.com",
    "yourdomain.com",
    "placeholder.com",
}

PLACEHOLDER_PATH_MARKERS: Set[str] = {
    "username",
    "your-username",
    "yourusername",
    "your-handle",
    "yourhandle",
    "your-repo",
    "john-doe",
    "placeholder",
}

URL_IN_TEXT_RE = re.compile(r"https?://[^\s|,;)\]>]+", re.IGNORECASE)
PROJECT_BULLET_RE = re.compile(r"^\s*(?:[•▪●◦■\-*–]|\d+[.)])\s+(.+)$")
PROJECT_TITLE_HINT_RE = re.compile(
    r"^(?:project\s*[:\-]\s*)?[A-Z][A-Za-z0-9_+.#/\- ]{2,55}(?:\s*[\|—–\-:]\s*.+)?$"
)


def _skill_pattern(term: str) -> re.Pattern:
    """Build a boundary-safe regex that works for C++, C#, .NET, Node.js, etc."""
    escaped = re.escape(term.strip())
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)


def _term_variants(skill: str) -> List[str]:
    """Return canonical skill name plus known aliases for evidence matching."""
    base = skill.strip()
    lower = base.lower()
    variants = [base]
    for canonical, aliases in SKILL_ALIASES.items():
        if lower == canonical:
            variants.extend(aliases)
        elif lower in aliases:
            variants.append(canonical)
            variants.extend(a for a in aliases if a != lower)
    return list(dict.fromkeys(v for v in variants if v))


def _skill_in_text(skill: str, text: str) -> bool:
    if not skill or not text:
        return False
    for variant in _term_variants(skill):
        if _skill_pattern(variant).search(text):
            return True
    return False


def _collect_urls(
    extracted_links: Optional[Dict[str, Any]],
    resume_text: str,
) -> List[Dict[str, Any]]:
    """Combine structured links from link_extractor with plain-text HTTP(S) URLs."""
    collected: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    if extracted_links and isinstance(extracted_links, dict):
        for rec in extracted_links.get("links") or []:
            if not isinstance(rec, dict) or not rec.get("is_valid", True):
                continue
            uri = str(rec.get("uri") or "").strip()
            if not uri.lower().startswith(("http://", "https://")):
                continue
            key = uri.lower().rstrip("/")
            if key in seen:
                continue
            seen.add(key)
            collected.append({
                "uri": uri,
                "category": rec.get("category", "other"),
                "source": rec.get("source", "extracted"),
                "visibility": rec.get("visibility", "plain_text"),
            })

    for match in URL_IN_TEXT_RE.findall(resume_text or ""):
        cleaned = match.strip().rstrip(".,;:)")
        key = cleaned.lower().rstrip("/")
        if not cleaned or key in seen:
            continue
        seen.add(key)
        host = (urlparse(cleaned).hostname or "").lower()
        if "github.com" in host:
            cat = "github"
        elif "linkedin.com" in host:
            cat = "linkedin"
        else:
            cat = "portfolio"
        collected.append({
            "uri": cleaned,
            "category": cat,
            "source": "plain_text",
            "visibility": "plain_text",
        })

    return collected


def audit_portfolio_links(
    extracted_links: Optional[Dict[str, Any]] = None,
    resume_text: str = "",
    projects_text: str = "",
) -> Dict[str, Any]:
    """Audit extracted URLs for placeholders, missing HTTPS, and unlinked projects."""
    urls = _collect_urls(extracted_links, resume_text)
    placeholder_urls: List[Dict[str, str]] = []
    insecure_http_urls: List[Dict[str, str]] = []
    valid_project_links: List[str] = []

    for item in urls:
        uri = item["uri"]
        parsed = urlparse(uri)
        scheme = (parsed.scheme or "").lower()
        host = (parsed.hostname or "").lower().lstrip("www.")
        path_parts = {p.lower() for p in (parsed.path or "").split("/") if p}

        is_placeholder = False
        if host in PLACEHOLDER_HOSTS or host.endswith(".local"):
            placeholder_urls.append({
                "uri": uri,
                "reason": f"Placeholder or local host '{host}'",
            })
            is_placeholder = True
        elif any(marker in path_parts for marker in PLACEHOLDER_PATH_MARKERS):
            placeholder_urls.append({
                "uri": uri,
                "reason": "Placeholder handle/slug in URL path",
            })
            is_placeholder = True

        if scheme == "http" and not is_placeholder:
            insecure_http_urls.append({
                "uri": uri,
                "reason": "Uses insecure HTTP instead of HTTPS",
            })

        if not is_placeholder and item["category"] in ("github", "portfolio"):
            valid_project_links.append(uri)

    # Detect unlinked project claims when a Projects section describes projects
    # without any valid GitHub/portfolio URL anywhere in the resume or section.
    unlinked_project_claims: List[str] = []
    proj_lines = [ln.strip() for ln in (projects_text or "").splitlines() if ln.strip()]
    project_has_url = bool(URL_IN_TEXT_RE.search(projects_text or "")) or bool(valid_project_links)

    if proj_lines and not project_has_url:
        for ln in proj_lines:
            # Skip bullet details; pick concise title-like project lines
            if PROJECT_BULLET_RE.match(ln):
                continue
            if 4 <= len(ln) <= 75 and PROJECT_TITLE_HINT_RE.match(ln):
                unlinked_project_claims.append(ln)
        if not unlinked_project_claims:
            unlinked_project_claims.append(proj_lines[0][:75])

    total_link_issues = (
        len(placeholder_urls) + len(insecure_http_urls) + len(unlinked_project_claims)
    )

    return {
        "total_urls_checked": len(urls),
        "valid_project_links": valid_project_links,
        "placeholder_urls": placeholder_urls,
        "insecure_http_urls": insecure_http_urls,
        "unlinked_project_claims": unlinked_project_claims[:5],
        "has_unlinked_projects": len(unlinked_project_claims) > 0,
        "total_issues": total_link_issues,
    }


def _grounding_rating(score: float) -> str:
    if score >= 80:
        return "Strongly Grounded"
    if score >= 60:
        return "Moderately Grounded"
    if score >= 35:
        return "Weakly Grounded"
    return "Unverified / Keyword-Stuffed"


def verify_claims(
    found_skills: Optional[Sequence[str]],
    resume_sections: Optional[Dict[str, str]] = None,
    extracted_links: Optional[Dict[str, Any]] = None,
    resume_text: str = "",
) -> Dict[str, Any]:
    """Cross-reference claimed skills against evidence sections and audit links.

    Args:
        found_skills: List of detected skills from skills_extractor.
        resume_sections: Mapping containing optional 'experience', 'projects',
            'certifications', 'skills', etc.
        extracted_links: Optional structured link dict from link_extractor.
        resume_text: Optional full plain text of the resume for URL scanning.
    """
    sections = resume_sections or {}
    experience_text = str(sections.get("experience") or "")
    projects_text = str(sections.get("projects") or "")
    certifications_text = str(sections.get("certifications") or "")

    # Deduplicate skills preserving order
    dedup_skills: List[str] = []
    seen_skills: Set[str] = set()
    for skill in found_skills or []:
        cleaned = str(skill or "").strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen_skills:
            seen_skills.add(key)
            dedup_skills.append(cleaned)

    evidence_backed: List[Dict[str, Any]] = []
    unverified_claims: List[str] = []
    section_counts = {"experience": 0, "projects": 0, "certifications": 0}

    for skill in dedup_skills:
        sources: List[str] = []
        if _skill_in_text(skill, experience_text):
            sources.append("experience")
            section_counts["experience"] += 1
        if _skill_in_text(skill, projects_text):
            sources.append("projects")
            section_counts["projects"] += 1
        if _skill_in_text(skill, certifications_text):
            sources.append("certifications")
            section_counts["certifications"] += 1

        if sources:
            evidence_backed.append({
                "skill": skill,
                "evidence_sections": sources,
                "strength": "strong" if ("experience" in sources or "projects" in sources) else "moderate",
            })
        else:
            unverified_claims.append(skill)

    total_skills = len(dedup_skills)
    backed_count = len(evidence_backed)
    orphan_count = len(unverified_claims)

    if total_skills > 0:
        skill_grounding_pct = round((backed_count / total_skills) * 100.0, 1)
    else:
        skill_grounding_pct = 0.0

    link_audit = audit_portfolio_links(
        extracted_links=extracted_links,
        resume_text=resume_text,
        projects_text=projects_text,
    )

    # Combine skill grounding with small deterministic penalties for bad/missing links
    link_penalty = min(
        20.0,
        len(link_audit["placeholder_urls"]) * 8.0
        + len(link_audit["insecure_http_urls"]) * 3.0
        + (5.0 if link_audit["has_unlinked_projects"] else 0.0),
    )
    overall_score = round(max(0.0, min(100.0, skill_grounding_pct - link_penalty)), 1) if total_skills > 0 else 0.0

    recommendations: List[str] = []
    if orphan_count > 0:
        sample = ", ".join(unverified_claims[:5])
        recommendations.append(
            f"Add concrete project or work-experience bullets demonstrating {orphan_count} "
            f"unverified skill(s) (e.g., {sample})."
        )
    if link_audit["placeholder_urls"]:
        recommendations.append(
            f"Replace {len(link_audit['placeholder_urls'])} placeholder/local URL(s) "
            "(such as localhost or example.com) with live public links."
        )
    if link_audit["insecure_http_urls"]:
        recommendations.append(
            f"Upgrade {len(link_audit['insecure_http_urls'])} insecure HTTP link(s) to HTTPS."
        )
    if link_audit["has_unlinked_projects"]:
        recommendations.append(
            "Link your Projects section entries to GitHub repositories or live demos "
            "so reviewers can verify your claims."
        )
    if total_skills > 0 and not experience_text.strip() and not projects_text.strip():
        recommendations.append(
            "No Experience or Projects section text was detected; add structured sections "
            "to substantiate your claimed skills."
        )

    return {
        "grounding_score": overall_score,
        "skill_grounding_percentage": skill_grounding_pct,
        "rating": _grounding_rating(overall_score) if total_skills > 0 else "No Skills Detected",
        "total_skills": total_skills,
        "evidence_backed_count": backed_count,
        "unverified_count": orphan_count,
        "evidence_backed": evidence_backed,
        "unverified_claims": unverified_claims,
        "section_evidence_counts": section_counts,
        "link_audit": link_audit,
        "recommendations": recommendations,
    }
