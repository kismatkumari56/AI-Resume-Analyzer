"""Multi-Week Milestone Study & Skill-Gap Learning Planner (Issue #189).

Prioritizes missing job-description skills by JD impact, groups them into a
structured 4-week or 8-week study schedule with effort hours and deliverable
checkpoints, and supports Markdown and JSON export.
"""

import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from analyzer.skills_extractor import SKILL_CATEGORIES

CATEGORY_HOURS: Dict[str, int] = {
    "Programming Languages": 12,
    "Data Science & AI": 12,
    "Web Development": 10,
    "Cloud & DevOps": 10,
    "Core Concepts": 10,
    "Databases": 8,
    "Tools": 6,
    "Soft Skills": 4,
    "Specialized Skills": 8,
}

CATEGORY_BASE_PRIORITY: Dict[str, int] = {
    "Programming Languages": 65,
    "Core Concepts": 60,
    "Databases": 55,
    "Web Development": 55,
    "Cloud & DevOps": 55,
    "Data Science & AI": 60,
    "Tools": 45,
    "Soft Skills": 35,
    "Specialized Skills": 50,
}

CATEGORY_DELIVERABLES: Dict[str, str] = {
    "Programming Languages": "Solve 5 core coding exercises and implement a clean CLI/service module using {skill}.",
    "Web Development": "Build a working interactive feature or REST endpoint with {skill} and write 3 automated tests.",
    "Databases": "Design a normalized schema, write indexed queries, and benchmark CRUD operations in {skill}.",
    "Cloud & DevOps": "Create a reproducible configuration pipeline or containerized deployment workflow using {skill}.",
    "Data Science & AI": "Train, evaluate, and document an end-to-end experiment notebook applying {skill} on a sample dataset.",
    "Core Concepts": "Diagram architecture trade-offs and implement a reference design demonstrating {skill}.",
    "Tools": "Configure {skill} cleanly inside an existing project repository and document key workflows.",
    "Soft Skills": "Prepare 2 structured STAR-method examples showcasing {skill} across past project outcomes.",
    "Specialized Skills": "Build a focused mini-project and README notes proving practical proficiency in {skill}.",
}

WEEK_PHASE_THEMES_4 = [
    "Week 1: Core Foundations & High-Impact Gaps",
    "Week 2: Applied Implementation & Feature Building",
    "Week 3: Integration, Tooling & Quality Checks",
    "Week 4: Capstone Proof-of-Work & Interview Readiness",
]

WEEK_PHASE_THEMES_8 = [
    "Week 1: Critical Foundation Concepts",
    "Week 2: Core Syntax, Patterns & Setup",
    "Week 3: Guided Project Implementation (Part 1)",
    "Week 4: Mid-Point Milestone & Architecture Review",
    "Week 5: Applied Integration & Data/API Workflows",
    "Week 6: Deployment, Testing & Edge-Case Hardening",
    "Week 7: Portfolio Artifact & Documentation Polish",
    "Week 8: Final Mock Review & Resume Bullet Update",
]

REQUIRED_CONTEXT_RE = re.compile(
    r"\b(?:required|must\s+have|essential|mandatory|minimum|core|strong\s+proficiency)\b",
    re.IGNORECASE,
)
PREFERRED_CONTEXT_RE = re.compile(
    r"\b(?:preferred|nice\s+to\s+have|bonus|plus|optional|desirable)\b",
    re.IGNORECASE,
)


def _build_skill_lookup() -> Tuple[Dict[str, str], Dict[str, List[str]]]:
    """Build canonical category and alias mappings from SKILL_CATEGORIES."""
    cat_map: Dict[str, str] = {}
    alias_map: Dict[str, List[str]] = {}
    for category, skills_dict in SKILL_CATEGORIES.items():
        for skill, aliases in skills_dict.items():
            cat_map[skill.lower()] = category
            alias_map[skill.lower()] = [skill] + list(aliases)
    return cat_map, alias_map


_SKILL_CATEGORY_MAP, _SKILL_ALIASES_MAP = _build_skill_lookup()


def _estimate_jd_impact(
    skill: str,
    job_description: str,
    order_index: int,
) -> Dict[str, Any]:
    """Score how critical a missing skill is to the provided job description."""
    category = _SKILL_CATEGORY_MAP.get(skill.lower(), "Specialized Skills")
    base = CATEGORY_BASE_PRIORITY.get(category, 50)
    jd_text = (job_description or "").strip()

    mentions = 0
    required_hits = 0
    preferred_hits = 0

    if jd_text:
        terms = _SKILL_ALIASES_MAP.get(skill.lower(), [skill])
        pattern = re.compile(
            "|".join(r"(?<!\w)" + re.escape(t) + r"(?!\w)" for t in terms),
            re.IGNORECASE,
        )
        for line in jd_text.splitlines():
            matches = list(pattern.finditer(line))
            if matches:
                mentions += len(matches)
                if REQUIRED_CONTEXT_RE.search(line):
                    required_hits += 1
                if PREFERRED_CONTEXT_RE.search(line):
                    preferred_hits += 1

    score = base
    if mentions >= 2:
        score += min(25, (mentions - 1) * 12)
    elif mentions == 1:
        score += 5

    if required_hits > 0:
        score += 20
    elif preferred_hits > 0:
        score -= 15

    # Mild tie-breaker rewarding earlier appearance in missing list
    score = max(10, min(100, score - min(order_index, 10)))

    if score >= 70:
        tier = "High"
    elif score >= 45:
        tier = "Medium"
    else:
        tier = "Low"

    hours = CATEGORY_HOURS.get(category, 8)
    deliverable_template = CATEGORY_DELIVERABLES.get(category, CATEGORY_DELIVERABLES["Specialized Skills"])

    return {
        "skill": skill,
        "category": category,
        "impact_score": score,
        "impact_tier": tier,
        "jd_mentions": mentions,
        "estimated_hours": hours,
        "deliverable": deliverable_template.format(skill=skill),
    }


def build_learning_plan(
    missing_skills: Optional[List[str]],
    job_description: str = "",
    weeks: Optional[int] = None,
) -> Dict[str, Any]:
    """Build a 4-week or 8-week milestone study plan prioritized by JD impact."""
    cleaned_skills: List[str] = []
    seen_lower = set()
    for s in (missing_skills or []):
        name = str(s).strip()
        if name and name.lower() not in seen_lower:
            seen_lower.add(name.lower())
            cleaned_skills.append(name)

    if weeks is None:
        target_weeks = 8 if len(cleaned_skills) > 6 else 4
    else:
        if weeks not in (4, 8):
            raise ValueError("Learning plan duration must be 4 or 8 weeks.")
        target_weeks = weeks

    if not cleaned_skills:
        return {
            "has_gaps": False,
            "duration_weeks": target_weeks,
            "total_skills": 0,
            "total_estimated_hours": 0,
            "prioritized_skills": [],
            "weeks": [],
            "summary": "All detected job requirements are already covered on your resume.",
        }

    assessed = [
        _estimate_jd_impact(skill, job_description, idx)
        for idx, skill in enumerate(cleaned_skills)
    ]
    assessed.sort(key=lambda item: (-item["impact_score"], -item["jd_mentions"], item["skill"].lower()))

    themes = WEEK_PHASE_THEMES_4 if target_weeks == 4 else WEEK_PHASE_THEMES_8

    # Partition prioritized skills sequentially so highest-impact skills start in Week 1
    week_buckets: List[List[Dict[str, Any]]] = [[] for _ in range(target_weeks)]
    if len(assessed) >= target_weeks:
        base_size, remainder = divmod(len(assessed), target_weeks)
        cursor = 0
        for w_idx in range(target_weeks):
            count = base_size + (1 if w_idx < remainder else 0)
            week_buckets[w_idx] = assessed[cursor:cursor + count]
            cursor += count
    else:
        # Spread fewer skills across early milestones cleanly, leaving consolidation weeks
        step = max(1, target_weeks // len(assessed))
        for idx, item in enumerate(assessed):
            slot = min(idx * step, target_weeks - 1)
            week_buckets[slot].append(item)

    schedule: List[Dict[str, Any]] = []
    total_hours = 0

    for w_idx in range(target_weeks):
        items = week_buckets[w_idx]
        if items:
            wk_hours = sum(i["estimated_hours"] for i in items)
            checkpoints = [f"{i['skill']}: {i['deliverable']}" for i in items]
            focus_skills = [i["skill"] for i in items]
            mode = "Skill Acquisition"
        else:
            # Consolidation/review week when fewer skills than weeks
            wk_hours = 4
            prev_skills = [s for prev in week_buckets[:w_idx] for s in prev]
            anchor = prev_skills[-1]["skill"] if prev_skills else assessed[0]["skill"]
            checkpoints = [
                f"Consolidate {anchor} concepts into a measurable resume project bullet with test coverage.",
                "Run a self-assessment quiz and update your GitHub README / portfolio links.",
            ]
            focus_skills = []
            mode = "Consolidation & Practice"

        total_hours += wk_hours
        schedule.append({
            "week": w_idx + 1,
            "theme": themes[w_idx],
            "mode": mode,
            "estimated_hours": wk_hours,
            "focus_skills": focus_skills,
            "skills": items,
            "checkpoints": checkpoints,
        })

    avg_hours = math.ceil(total_hours / target_weeks)
    summary = (
        f"{target_weeks}-week roadmap covering {len(assessed)} missing skill(s) "
        f"(~{total_hours} total hours, ~{avg_hours} hrs/week)."
    )

    return {
        "has_gaps": True,
        "duration_weeks": target_weeks,
        "total_skills": len(assessed),
        "total_estimated_hours": total_hours,
        "avg_weekly_hours": avg_hours,
        "prioritized_skills": assessed,
        "weeks": schedule,
        "summary": summary,
    }


def export_learning_plan_markdown(plan: Optional[Dict[str, Any]]) -> str:
    """Render a learning plan dictionary as a structured Markdown study schedule."""
    if not plan or not plan.get("has_gaps"):
        msg = (plan or {}).get("summary") or "No skill gaps identified."
        return f"# Skill-Gap Learning Plan\n\n{msg}\n"

    lines: List[str] = [
        f"# {plan['duration_weeks']}-Week Skill-Gap Learning Plan",
        "",
        f"**Summary:** {plan['summary']}",
        f"**Total Missing Skills:** {plan['total_skills']} | **Total Estimated Effort:** {plan['total_estimated_hours']} hrs",
        "",
        "## Prioritized Skills (By JD Impact)",
        "",
        "| Priority | Skill | Category | Impact | Est. Hours |",
        "| --- | --- | --- | --- | --- |",
    ]

    for idx, item in enumerate(plan.get("prioritized_skills", []), start=1):
        lines.append(
            f"| {idx} | {item['skill']} | {item['category']} | {item['impact_tier']} ({item['impact_score']}) | {item['estimated_hours']}h |"
        )

    lines.append("")
    lines.append("## Weekly Milestones & Deliverable Checkpoints")
    lines.append("")

    for wk in plan.get("weeks", []):
        lines.append(f"### {wk['theme']} (~{wk['estimated_hours']} hrs)")
        if wk.get("focus_skills"):
            lines.append(f"**Focus Skills:** {', '.join(wk['focus_skills'])}")
        for cp in wk.get("checkpoints", []):
            lines.append(f"- [ ] {cp}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def export_learning_plan_json(plan: Optional[Dict[str, Any]], indent: int = 2) -> str:
    """Serialize a learning plan dictionary cleanly to formatted JSON."""
    payload = plan if plan is not None else build_learning_plan([])
    return json.dumps(payload, indent=indent, ensure_ascii=False)
