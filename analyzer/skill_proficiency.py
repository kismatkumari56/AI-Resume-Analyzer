"""Temporal Skill Recency & Career Trajectory Proficiency Estimator (Issue #164).

Associates extracted skills with dated blocks across Experience, Internships,
Projects, and Education, merges overlapping date intervals to avoid double-counting
duration, classifies recency and contextual proficiency tiers, and summarizes
career progression over time.
"""

from datetime import date
import re
from typing import Any, Dict, List, Optional, Tuple

from analyzer.section_detector import extract_sections
from analyzer.skills_extractor import _SKILL_PATTERNS, extract_skills

MONTH_MAP: Dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_MONTH_NAMES_PATTERN = "|".join(sorted(MONTH_MAP.keys(), key=len, reverse=True))

# Matches "Jan 2021 - Present", "2020 - 2023", "03/2021 - 08/2023", "September 2019 – Current"
DATE_RANGE_RE = re.compile(
    rf"(?:(?P<sm>{_MONTH_NAMES_PATTERN})\s*\.?,?\s*|(?P<sm_num>0?[1-9]|1[0-2])[/-])?"
    rf"(?P<sy>(?:19|20)\d{{2}})\s*[-–—to]+\s*"
    rf"(?:"
    rf"(?P<present>present|current|now|ongoing|till\s*date)|"
    rf"(?:(?P<em>{_MONTH_NAMES_PATTERN})\s*\.?,?\s*|(?P<em_num>0?[1-9]|1[0-2])[/-])?(?P<ey>(?:19|20)\d{{2}})"
    rf")",
    re.IGNORECASE,
)

# Matches standalone parenthetical/header year like "(2024)" or "Project Alpha | 2023"
SINGLE_YEAR_RE = re.compile(
    rf"(?:(?P<m>{_MONTH_NAMES_PATTERN})\s*\.?,?\s*)?\b(?P<y>(?:19|20)\d{{2}})\b",
    re.IGNORECASE,
)

RECENCY_PRIORITY: Dict[str, int] = {
    "Current / Active": 3,
    "Recent (1-2 yrs)": 2,
    "Older (3+ yrs)": 1,
    "Undated": 0,
}

PROFICIENCY_PRIORITY: Dict[str, int] = {
    "Core / Production": 2,
    "Project / Applied": 1,
    "Listed Only": 0,
}

SENIORITY_RULES: List[Tuple[int, str, Tuple[str, ...]]] = [
    (5, "Principal / Architect / Director", ("principal", "architect", "director", "vp ", "chief", "cto", "head of")),
    (4, "Senior / Lead / Staff", ("senior", "sr.", "sr ", "lead", "staff", "manager", "tech lead")),
    (3, "Mid-Level / Engineer", ("engineer", "developer", "analyst", "scientist", "consultant", "specialist", "programmer")),
    (2, "Junior / Associate", ("junior", "jr.", "jr ", "associate", "entry", "trainee", "graduate")),
    (1, "Intern / Academic", ("intern", "internship", "apprentice", "student", "b.tech", "b.e", "bachelor", "master", "m.tech", "university", "college", "msc", "bsc")),
]

_SKILL_PATTERN_MAP = {skill: patterns for skill, patterns in _SKILL_PATTERNS}

TIMELINE_SECTIONS: List[Tuple[str, str]] = [
    ("experience", "Work Experience"),
    ("internships", "Internships"),
    ("projects", "Projects"),
    ("education", "Education"),
]


def _parse_date_range(line: str, ref_date: date) -> Optional[Dict[str, Any]]:
    """Parse a date interval or standalone year from a heading/metadata line."""
    m = DATE_RANGE_RE.search(line)
    if m:
        sy = int(m.group("sy"))
        sm_name = (m.group("sm") or "").lower()
        sm_num = m.group("sm_num")
        sm = MONTH_MAP[sm_name] if sm_name in MONTH_MAP else (int(sm_num) if sm_num else 1)

        start_idx = sy * 12 + (sm - 1)
        is_current = bool(m.group("present"))

        if is_current:
            ey, em = ref_date.year, ref_date.month
            end_idx = ey * 12 + em
            label = m.group(0).strip()
        else:
            ey = int(m.group("ey"))
            em_name = (m.group("em") or "").lower()
            em_num = m.group("em_num")
            if em_name or em_num:
                em = MONTH_MAP[em_name] if em_name in MONTH_MAP else int(em_num)
                end_idx = ey * 12 + em
            elif not (sm_name or sm_num):
                # Year-only range e.g. 2021 - 2023 -> half-open [Jan 2021, Jan 2023) = 24 months
                em = 12
                end_idx = ey * 12 if ey > sy else sy * 12 + 6
            else:
                em = 12
                end_idx = ey * 12 + 12
            label = m.group(0).strip()

        if end_idx <= start_idx:
            end_idx = start_idx + 1

        return {
            "start_idx": start_idx,
            "end_idx": end_idx,
            "start_year": sy,
            "end_year": ey,
            "is_current": is_current,
            "label": label,
            "span_text": m.group(0),
        }

    # Single-year fallback (e.g. "(2024)" in a Project or Education header line)
    if len(line) <= 100:
        ym = SINGLE_YEAR_RE.search(line)
        if ym:
            yr = int(ym.group("y"))
            m_name = (ym.group("m") or "").lower()
            month = MONTH_MAP.get(m_name)
            if month is not None:
                start_idx = yr * 12 + (month - 1)
                end_idx = start_idx + 1
            else:
                start_idx = yr * 12
                end_idx = yr * 12 + 6
            return {
                "start_idx": start_idx,
                "end_idx": end_idx,
                "start_year": yr,
                "end_year": yr,
                "is_current": False,
                "label": ym.group(0).strip(),
                "span_text": ym.group(0),
            }

    return None


def merge_month_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping or adjacent [start, end) month intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: List[Tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _classify_seniority(title_text: str, section_key: str) -> Tuple[int, str]:
    """Map a role/entry title to a seniority rank and label."""
    if section_key == "internships":
        return (1, "Intern / Academic")
    lower = title_text.lower()
    for rank, label, keywords in SENIORITY_RULES:
        if any(kw in lower for kw in keywords):
            return (rank, label)
    if section_key == "education":
        return (1, "Intern / Academic")
    if section_key == "projects":
        return (2, "Project Contributor")
    return (3, "Mid-Level / Engineer")


def _extract_section_blocks(
    sections: Dict[str, str],
    ref_date: date,
) -> List[Dict[str, Any]]:
    """Extract dated and undated entry blocks from experience, internships, projects, education."""
    blocks: List[Dict[str, Any]] = []

    for sec_key, sec_title in TIMELINE_SECTIONS:
        sec_text = (sections.get(sec_key) or "").strip()
        if not sec_text:
            continue

        current_block: Optional[Dict[str, Any]] = None
        pending_title: Optional[str] = None
        pending_placeholder_idx: Optional[int] = None

        for raw_line in sec_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            is_bullet = line[0] in ("-", "•", "*", "▪", "●", "◦", "■")
            parsed_date = None if is_bullet else _parse_date_range(line, ref_date)

            if parsed_date:
                # Strip date token cleanly to derive entry title; fall back to previous non-bullet header line
                cleaned_title = line.replace(parsed_date["span_text"], "").strip(" |()[]-–—,\t")
                promoted_lines = [line]
                if not cleaned_title and pending_title:
                    cleaned_title = pending_title
                    if pending_placeholder_idx is not None and pending_placeholder_idx == len(blocks) - 1:
                        prev_blk = blocks.pop()
                        promoted_lines = prev_blk["lines"] + [line]
                elif not cleaned_title:
                    cleaned_title = sec_title

                pending_title = None
                pending_placeholder_idx = None
                current_block = {
                    "section_key": sec_key,
                    "section_title": sec_title,
                    "title": cleaned_title,
                    "date_info": parsed_date,
                    "lines": promoted_lines,
                }
                blocks.append(current_block)
            else:
                if current_block is not None:
                    if not is_bullet and len(line) <= 80:
                        pending_title = line.strip(" |,-–—")
                        pending_placeholder_idx = None
                    else:
                        pending_title = None
                        pending_placeholder_idx = None
                    current_block["lines"].append(line)
                else:
                    current_block = {
                        "section_key": sec_key,
                        "section_title": sec_title,
                        "title": line.lstrip("-•*▪●◦■ ").strip() or sec_title,
                        "date_info": None,
                        "lines": [line],
                    }
                    blocks.append(current_block)
                    if not is_bullet and len(line) <= 80:
                        pending_title = line.strip(" |,-–—")
                        pending_placeholder_idx = len(blocks) - 1

    return blocks


def _classify_recency_tier(
    is_current: bool,
    latest_end_year: Optional[int],
    ref_year: int,
) -> str:
    """Classify a skill's recency tier relative to reference year."""
    if is_current:
        return "Current / Active"
    if latest_end_year is None:
        return "Undated"
    age = max(0, ref_year - latest_end_year)
    if age == 0:
        return "Current / Active"
    if age <= 2:
        return "Recent (1-2 yrs)"
    return "Older (3+ yrs)"


def estimate_skill_proficiency(
    resume_text: Optional[str],
    resume_sections: Optional[Dict[str, str]] = None,
    found_skills: Optional[List[str]] = None,
    reference_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Estimate per-skill duration, recency, contextual proficiency, and career trajectory."""
    raw = (resume_text or "").strip()
    ref_date = reference_date or date.today()

    if not raw:
        return {
            "skills": [],
            "career_trajectory": [],
            "trajectory_summary": "No dated career timeline detected.",
            "stats": {
                "total_skills": 0,
                "current_count": 0,
                "recent_count": 0,
                "older_count": 0,
                "undated_count": 0,
                "dated_entries_count": 0,
            },
        }

    raw_sections = resume_sections if resume_sections is not None else extract_sections(raw)
    sections = {str(k).strip().lower(): v for k, v in raw_sections.items()}
    skills = list(found_skills) if found_skills is not None else extract_skills(raw)

    blocks = _extract_section_blocks(sections, ref_date)

    # Build Career Trajectory from dated Experience & Internships blocks
    trajectory_entries: List[Dict[str, Any]] = []
    for blk in blocks:
        d = blk["date_info"]
        if d is not None and blk["section_key"] in ("experience", "internships"):
            rank, level_label = _classify_seniority(blk["title"], blk["section_key"])
            duration_months = max(1, d["end_idx"] - d["start_idx"])
            trajectory_entries.append({
                "title": blk["title"],
                "section": blk["section_title"],
                "period": d["label"],
                "start_idx": d["start_idx"],
                "end_idx": d["end_idx"],
                "start_year": d["start_year"],
                "end_year": d["end_year"],
                "is_current": d["is_current"],
                "duration_months": duration_months,
                "seniority_rank": rank,
                "seniority_level": level_label,
            })

    trajectory_entries.sort(key=lambda item: (item["start_idx"], item["end_idx"]))

    if trajectory_entries:
        levels_progression: List[str] = []
        for entry in trajectory_entries:
            lvl = entry["seniority_level"]
            if not levels_progression or levels_progression[-1] != lvl:
                levels_progression.append(lvl)
        trajectory_summary = (
            " -> ".join(levels_progression)
            if len(levels_progression) > 1
            else f"{levels_progression[0]} ({len(trajectory_entries)} dated role{'s' if len(trajectory_entries) > 1 else ''})"
        )
    else:
        trajectory_summary = "No dated experience roles detected; skills evaluated from context."

    # Evaluate each skill across dated and undated blocks
    estimated_skills: List[Dict[str, Any]] = []
    for skill in skills:
        patterns = _SKILL_PATTERN_MAP.get(skill, [re.compile(r"\b" + re.escape(skill) + r"\b", re.IGNORECASE)])

        dated_intervals: List[Tuple[int, int]] = []
        is_current = False
        latest_end_year: Optional[int] = None
        contexts: List[str] = []
        has_work_context = False
        has_applied_context = False

        for blk in blocks:
            blk_text = "\n".join(blk["lines"])
            if not any(pat.search(blk_text) for pat in patterns):
                continue

            sec_key = blk["section_key"]
            if sec_key in ("experience", "internships"):
                has_work_context = True
            elif sec_key in ("projects", "education"):
                has_applied_context = True

            d = blk["date_info"]
            if d is not None:
                dated_intervals.append((d["start_idx"], d["end_idx"]))
                if d["is_current"]:
                    is_current = True
                if latest_end_year is None or d["end_year"] > latest_end_year:
                    latest_end_year = d["end_year"]
                contexts.append(f"{blk['title']} ({d['label']})")
            else:
                contexts.append(f"{blk['section_title']} (Undated)")

        merged = merge_month_intervals(dated_intervals)
        total_months = sum(end - start for start, end in merged)
        total_years = round(total_months / 12.0, 1)

        recency_tier = _classify_recency_tier(is_current, latest_end_year, ref_date.year)

        if has_work_context:
            proficiency = "Core / Production"
        elif has_applied_context:
            proficiency = "Project / Applied"
        else:
            proficiency = "Listed Only"

        if total_months >= 12:
            duration_label = f"{total_years:.1f} yrs ({total_months} mos)"
        elif total_months > 0:
            duration_label = f"{total_months} mos"
        else:
            duration_label = "Undated"

        estimated_skills.append({
            "skill": skill,
            "cumulative_months": total_months,
            "cumulative_years": total_years,
            "duration_label": duration_label,
            "recency_tier": recency_tier,
            "proficiency_level": proficiency,
            "is_current": is_current,
            "latest_end_year": latest_end_year,
            "contexts": list(dict.fromkeys(contexts))[:4],
        })

    # Rank current & core & longer-tenured skills above legacy/undated skills
    estimated_skills.sort(
        key=lambda item: (
            -RECENCY_PRIORITY.get(item["recency_tier"], 0),
            -PROFICIENCY_PRIORITY.get(item["proficiency_level"], 0),
            -item["cumulative_months"],
            item["skill"].lower(),
        )
    )

    stats = {
        "total_skills": len(estimated_skills),
        "current_count": sum(1 for s in estimated_skills if s["recency_tier"] == "Current / Active"),
        "recent_count": sum(1 for s in estimated_skills if s["recency_tier"] == "Recent (1-2 yrs)"),
        "older_count": sum(1 for s in estimated_skills if s["recency_tier"] == "Older (3+ yrs)"),
        "undated_count": sum(1 for s in estimated_skills if s["recency_tier"] == "Undated"),
        "dated_entries_count": len(trajectory_entries),
    }

    return {
        "skills": estimated_skills,
        "career_trajectory": trajectory_entries,
        "trajectory_summary": trajectory_summary,
        "stats": stats,
    }
