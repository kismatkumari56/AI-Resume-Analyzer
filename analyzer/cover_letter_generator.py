"""Evidence-Backed Cover Letter Outline & Talking Points Generator (Issue #143).

Deterministically builds a tailored, evidence-backed cover letter draft and
structured talking points grounded in:
- Matched skills (and semantically related JD skills)
- Quantified resume achievements and metrics
- Top resume projects and experience highlights
- Target role details parsed from the job description

Supports exporting the generated draft and talking points as `.txt` or `.md`.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from analyzer.section_detector import extract_sections, normalize_heading
from analyzer.skills_extractor import extract_skills

METRIC_EVIDENCE_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?x\b|\b\d+[kKmMbB]\b|"
    r"[$₹]\s?\d+(?:,\d{3})*(?:\.\d+)?|\b\d{2,}\s*(?:users|clients|requests|queries|students|engineers|ms|seconds|minutes|hours)\b)",
    re.IGNORECASE,
)

ACTION_LINE_RE = re.compile(
    r"\b(?:built|developed|engineered|designed|implemented|optimized|reduced|"
    r"increased|improved|led|architected|automated|deployed|created|delivered|launched)\b",
    re.IGNORECASE,
)

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"(?:\+?\d[\d\s()-]{8,}\d)")


def _extract_candidate_name(resume_text: str) -> str:
    """Infer candidate display name from header lines without guessing nonexistent names."""
    for line in resume_text.splitlines()[:4]:
        stripped = line.strip()
        if not stripped or normalize_heading(stripped) is not None:
            continue
        head = re.split(r"[|•·]|(?:\s{2,})", stripped)[0].strip()
        if "@" in head or "http" in head.lower() or PHONE_RE.search(head) or any(c.isdigit() for c in head):
            continue
        words = re.findall(r"[A-Za-z][A-Za-z'\-]*", head)
        if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words):
            return " ".join(words)
    return "[Your Name]"


def _extract_target_role_and_company(job_description: Optional[str]) -> Tuple[str, str]:
    """Extract target role title and optional company name from a job description."""
    raw = (job_description or "").strip()
    if not raw:
        return "[Target Role]", "[Company Name]"

    role_title = "[Target Role]"
    company_name = "[Company Name]"

    first_lines = [l.strip() for l in raw.splitlines() if l.strip()][:5]
    if first_lines:
        first = first_lines[0]
        # Handle "Seeking a Senior Backend Engineer at Acme Corp" or direct title line
        seeking_match = re.search(
            r"\b(?:seeking|hiring|looking\s+for)\s+(?:an?\s+)?([A-Z][A-Za-z0-9 /\-&]{3,45}?)(?:\s+(?:to|who|with|proficient|skilled|at)\b|[.,]|$)",
            first,
            re.IGNORECASE,
        )
        if seeking_match:
            role_title = seeking_match.group(1).strip(" .:-")
        else:
            cleaned = re.sub(
                r"^(?:role|title|position|job title)\s*[:\-]\s*",
                "",
                first,
                flags=re.IGNORECASE,
            ).strip()
            if 3 <= len(cleaned) <= 55 and not cleaned.endswith("."):
                role_title = cleaned

    for line in first_lines:
        comp_match = re.search(
            r"\b(?i:company\s*[:\-]\s*|join\s+|at\s+)([A-Z][A-Za-z0-9&.\- ]{2,35})(?=[,\n.]|\s+(?:in|for|to|where|with|seeking|who)\b|$)",
            line,
        )
        if comp_match:
            candidate = comp_match.group(1).strip(" .,-")
            if candidate.lower() not in {"our", "your", "the", "a", "an"} and candidate != role_title:
                company_name = candidate
                break

    return role_title, company_name


def _extract_quantified_achievements(
    resume_text: str,
    sections: Dict[str, str],
    priority_skills: List[str],
    limit: int = 3,
) -> List[str]:
    """Select the strongest quantified accomplishments and action lines from experience/projects."""
    candidate_blocks = [
        sections.get("experience", ""),
        sections.get("projects", ""),
        sections.get("achievements", ""),
        sections.get("internships", ""),
    ]
    source_text = "\n".join(b for b in candidate_blocks if b and b.strip()).strip() or resume_text

    scored: List[Tuple[int, str]] = []
    seen = set()
    priority_lower = [s.lower() for s in priority_skills]

    for line in source_text.splitlines():
        clean = re.sub(r"^[\s•▪●◦■\-*–]+", "", line).strip()
        if len(clean) < 20 or normalize_heading(clean) is not None:
            continue
        if "@" in clean or clean.lower().startswith(("http://", "https://")):
            continue
        norm_key = clean.lower()
        if norm_key in seen:
            continue

        has_metric = bool(METRIC_EVIDENCE_RE.search(clean))
        has_action = bool(ACTION_LINE_RE.search(clean))
        if not has_metric and not has_action:
            continue

        seen.add(norm_key)
        skill_hits = sum(1 for sk in priority_lower if re.search(r"\b" + re.escape(sk) + r"\b", norm_key))
        score = (10 if has_metric else 0) + (3 if has_action else 0) + skill_hits * 2
        scored.append((score, clean))

    scored.sort(key=lambda item: (-item[0], -len(item[1])))
    return [item[1] for item in scored[:limit]]


def _extract_top_projects(sections: Dict[str, str], limit: int = 2) -> List[Dict[str, Any]]:
    """Extract concise summaries of top projects from the Projects section."""
    proj_text = (sections.get("projects") or "").strip()
    if not proj_text:
        return []

    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", proj_text) if b.strip()]
    if len(raw_blocks) == 1:
        lines = [l.strip() for l in raw_blocks[0].splitlines() if l.strip()]
        blocks: List[str] = []
        current: List[str] = []
        for line in lines:
            is_title = (line[0] not in "•-*▪◦" and len(line) <= 65 and not line.endswith("."))
            if is_title and current:
                blocks.append("\n".join(current))
                current = [line]
            else:
                current.append(line)
        if current:
            blocks.append("\n".join(current))
    else:
        blocks = raw_blocks

    projects: List[Dict[str, Any]] = []
    for block in blocks[:limit]:
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        title = re.sub(r"^[\s#*\-•▪●◦■~_:]+|[\s*#\-~_:]+$", "", lines[0]).strip()
        title = re.split(r"\s*[|—]\s*", title)[0].strip() or "Technical Project"
        techs = extract_skills(block)
        metrics = METRIC_EVIDENCE_RE.findall(block)
        detail = re.sub(r"^[\s•▪●◦■\-*–]+", "", lines[1]).strip() if len(lines) > 1 else ""
        projects.append({
            "title": title,
            "technologies": techs,
            "metrics": metrics,
            "detail": detail,
        })
    return projects


def _format_draft_text(
    candidate_name: str,
    target_role: str,
    target_company: str,
    outline: Dict[str, str],
    talking_points: List[Dict[str, str]],
) -> str:
    """Format the structured cover letter outline & talking points as plain text (.txt)."""
    lines = [
        f"COVER LETTER DRAFT: {target_role} ({target_company})",
        "=" * 60,
        "",
        outline["greeting"],
        "",
        outline["opening"],
        "",
        outline["technical_alignment"],
        "",
        outline["evidence_and_impact"],
        "",
        outline["closing"],
        "",
        outline["sign_off"],
        candidate_name,
        "",
        "KEY EVIDENCE-BACKED TALKING POINTS",
        "-" * 40,
    ]
    for idx, tp in enumerate(talking_points, start=1):
        lines.append(f"{idx}. [{tp['theme']}] {tp['pitch_point']}")
        lines.append(f"   Evidence: {tp['evidence']}")
    return "\n".join(lines).strip() + "\n"


def _format_draft_markdown(
    candidate_name: str,
    target_role: str,
    target_company: str,
    outline: Dict[str, str],
    talking_points: List[Dict[str, str]],
) -> str:
    """Format the structured cover letter outline & talking points as Markdown (.md)."""
    lines = [
        f"# Cover Letter Draft — {target_role}",
        f"**Target Company:** {target_company}",
        "",
        "## Cover Letter",
        "",
        outline["greeting"],
        "",
        outline["opening"],
        "",
        outline["technical_alignment"],
        "",
        outline["evidence_and_impact"],
        "",
        outline["closing"],
        "",
        f"{outline['sign_off']}  ",
        f"**{candidate_name}**",
        "",
        "## Key Evidence-Backed Talking Points",
        "",
    ]
    for tp in talking_points:
        lines.append(f"- **{tp['theme']}:** {tp['pitch_point']}")
        lines.append(f"  - *Grounded Evidence:* {tp['evidence']}")
    return "\n".join(lines).strip() + "\n"


def generate_cover_letter(
    resume_text: Optional[str],
    found_skills: Optional[List[str]] = None,
    resume_sections: Optional[Dict[str, str]] = None,
    job_match: Optional[Dict[str, Any]] = None,
    job_description: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministically build an evidence-backed cover letter outline and talking points."""
    raw = (resume_text or "").strip()
    if not raw:
        return {
            "has_content": False,
            "has_job_description": False,
            "candidate_name": "[Your Name]",
            "target_role": "[Target Role]",
            "target_company": "[Company Name]",
            "matched_skills_used": [],
            "quantified_achievements": [],
            "highlighted_projects": [],
            "talking_points": [],
            "outline": {},
            "draft_txt": "",
            "draft_md": "",
        }

    sections = resume_sections if resume_sections is not None else extract_sections(raw)
    all_skills = list(found_skills) if found_skills is not None else extract_skills(raw)
    jm = job_match or {}
    has_jd = bool(jm.get("has_job_description") or (job_description and job_description.strip()))

    candidate_name = _extract_candidate_name(raw)
    target_role, target_company = _extract_target_role_and_company(job_description)

    matched_skills = list(jm.get("matching_skills") or [])
    related_skills = [
        f"{item['matched_skill']} (transferable to {item['required_skill']})"
        for item in (jm.get("semantically_related_skills") or [])
        if item.get("matched_skill") and item.get("required_skill")
    ]
    core_skills_used = matched_skills if matched_skills else all_skills[:6]
    if not core_skills_used:
        core_skills_used = ["software engineering"]

    achievements = _extract_quantified_achievements(raw, sections, core_skills_used, limit=3)
    top_projects = _extract_top_projects(sections, limit=2)

    skills_phrase = ", ".join(core_skills_used[:5])
    greeting = f"Dear Hiring Manager at {target_company}," if target_company != "[Company Name]" else "Dear Hiring Team,"

    if has_jd:
        opening = (
            f"I am excited to apply for the {target_role} position"
            + (f" at {target_company}" if target_company != "[Company Name]" else "")
            + f". With hands-on experience in {skills_phrase}, I bring practical engineering delivery "
              f"closely aligned with your team's technical requirements."
        )
    else:
        opening = (
            f"I am writing to express my strong interest in the {target_role} role"
            + (f" at {target_company}" if target_company != "[Company Name]" else "")
            + f". My technical background in {skills_phrase} and project delivery experience position me to contribute effectively from day one."
        )

    technical_alignment = f"Across my work, I have applied {skills_phrase} to build reliable, maintainable systems."
    if related_skills:
        technical_alignment += f" In addition, my experience with {', '.join(related_skills[:2])} provides a strong bridge to your adjacent stack."

    if achievements:
        top_ev = achievements[0].rstrip(".")
        evidence_and_impact = f"Notably, in my previous work I delivered measurable impact: {top_ev}."
        if len(achievements) > 1:
            second_ev = achievements[1].rstrip(".")
            evidence_and_impact += f" I also demonstrated ownership when I {second_ev[0].lower() + second_ev[1:] if len(second_ev) > 1 else second_ev}."
    elif top_projects:
        proj = top_projects[0]
        proj_techs = ", ".join(proj["technologies"][:4]) or skills_phrase
        evidence_and_impact = (
            f"A representative example of my hands-on execution is '{proj['title']}', "
            f"where I utilized {proj_techs}."
        )
    else:
        evidence_and_impact = (
            f"Throughout my academic and technical background, I have focused on applying {skills_phrase} "
            "to solve real-world engineering challenges cleanly."
        )

    missing_skills = list(jm.get("missing_skills") or [])
    if missing_skills:
        closing = (
            f"I am eager to deepen my experience with {', '.join(missing_skills[:2])} alongside my core strengths in "
            f"{core_skills_used[0]} to support {target_company}'s goals. Thank you for considering my application."
        )
    else:
        closing = (
            f"I welcome the opportunity to discuss how my background in {skills_phrase} can contribute to "
            f"{target_company}'s engineering objectives. Thank you for your time and consideration."
        )

    outline = {
        "greeting": greeting,
        "opening": opening,
        "technical_alignment": technical_alignment,
        "evidence_and_impact": evidence_and_impact,
        "closing": closing,
        "sign_off": "Sincerely,",
    }

    # Build key evidence-backed talking points
    talking_points: List[Dict[str, str]] = [
        {
            "theme": "Core Technical Alignment",
            "evidence": f"Skills matched from resume: {', '.join(core_skills_used[:6])}",
            "pitch_point": (
                f"Lead by emphasizing production/project familiarity with {skills_phrase}"
                + (f" ({jm.get('match_percentage')}% overall role alignment)." if has_jd and jm.get("match_percentage") is not None else ".")
            ),
        }
    ]

    for ach in achievements[:2]:
        has_num = bool(METRIC_EVIDENCE_RE.search(ach))
        talking_points.append({
            "theme": "Quantified Impact & Delivery" if has_num else "Hands-On Execution",
            "evidence": ach,
            "pitch_point": f"Highlight concrete outcome and your direct role in achieving: \"{ach}\"",
        })

    for proj in top_projects[:1]:
        proj_stack = ", ".join(proj["technologies"][:4]) or "key technologies"
        talking_points.append({
            "theme": "Project Deep-Dive",
            "evidence": f"Project '{proj['title']}' ({proj_stack})",
            "pitch_point": f"Walk the recruiter through architectural choices and results in '{proj['title']}'.",
        })

    if missing_skills:
        talking_points.append({
            "theme": "Growth & Ramp-Up Narrative",
            "evidence": f"Target role lists {', '.join(missing_skills[:3])}",
            "pitch_point": f"Frame your ramp-up plan for {', '.join(missing_skills[:2])} by connecting it to your foundation in {core_skills_used[0]}.",
        })

    draft_txt = _format_draft_text(candidate_name, target_role, target_company, outline, talking_points)
    draft_md = _format_draft_markdown(candidate_name, target_role, target_company, outline, talking_points)

    return {
        "has_content": True,
        "has_job_description": has_jd,
        "candidate_name": candidate_name,
        "target_role": target_role,
        "target_company": target_company,
        "matched_skills_used": core_skills_used,
        "quantified_achievements": achievements,
        "highlighted_projects": [p["title"] for p in top_projects],
        "talking_points": talking_points,
        "outline": outline,
        "draft_txt": draft_txt,
        "draft_md": draft_md,
    }


def export_cover_letter(cover_letter_data: Dict[str, Any], fmt: str = "txt") -> Tuple[bytes, str, str]:
    """Export the generated cover letter & talking points as `.txt` or `.md` bytes.

    Returns (file_bytes, mimetype, download_filename).
    Raises ValueError for unsupported format or invalid payload.
    """
    if not isinstance(cover_letter_data, dict):
        raise ValueError("Invalid cover letter payload.")

    fmt_clean = (fmt or "").strip().lower().lstrip(".")
    if fmt_clean == "txt":
        content = cover_letter_data.get("draft_txt") or ""
        return content.encode("utf-8"), "text/plain; charset=utf-8", "cover-letter-draft.txt"
    if fmt_clean == "md":
        content = cover_letter_data.get("draft_md") or ""
        return content.encode("utf-8"), "text/markdown; charset=utf-8", "cover-letter-draft.md"

    raise ValueError(f"Unsupported cover letter export format: {fmt!r}")
