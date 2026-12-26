"""Side-by-side resume comparison module (Before vs. After / v1 vs. v2).

Compares two resume versions across overall score, category breakdowns,
ATS readiness, detected skills, and section-by-section content diffs.
"""

from typing import Any, Dict, List, Optional

from analyzer.ats_checker import analyze_ats
from analyzer.readability_analyzer import analyze_readability
from analyzer.resume_scorer import CATEGORY_MAX_SCORES, calculate_resume_score
from analyzer.section_detector import extract_sections
from analyzer.skills_extractor import extract_skills

TRACKED_SECTIONS: List[tuple] = [
    ("summary", "Summary / Objective"),
    ("skills", "Skills"),
    ("experience", "Experience"),
    ("projects", "Projects"),
    ("education", "Education"),
    ("certifications", "Certifications"),
    ("achievements", "Achievements"),
]


def analyze_resume_snapshot(
    text: Optional[str],
    label: str = "Resume",
) -> Dict[str, Any]:
    """Compute a normalized analysis snapshot for a single resume text.

    Args:
        text: Extracted plain text of the resume.
        label: Display label for this resume version (e.g. filename).

    Returns:
        Dictionary with score, breakdown, ATS score, skills, sections, and readability.
    """
    safe_text = text or ""
    found_skills = extract_skills(safe_text)
    score_data = calculate_resume_score(safe_text)
    ats_result = analyze_ats(safe_text, found_skills)
    sections = extract_sections(safe_text)
    readability = analyze_readability(safe_text)

    section_stats: Dict[str, Dict[str, Any]] = {}
    for key, _display in TRACKED_SECTIONS:
        content = (sections.get(key) or "").strip()
        words = len(content.split()) if content else 0
        section_stats[key] = {
            "present": bool(content),
            "word_count": words,
        }

    return {
        "label": label,
        "score": int(score_data.get("score", 0)),
        "breakdown": dict(score_data.get("breakdown", {})),
        "ats_score": int(ats_result.get("score", 0)),
        "skills": list(found_skills),
        "skill_count": len(found_skills),
        "word_count": int(score_data.get("word_count", 0)),
        "reading_level": readability.get("reading_level", "N/A"),
        "sections": section_stats,
    }


def _classify_section_status(
    before_present: bool,
    after_present: bool,
    word_delta: int,
) -> str:
    """Classify how a section changed between two resume versions."""
    if not before_present and after_present:
        return "added"
    if before_present and not after_present:
        return "removed"
    if not before_present and not after_present:
        return "missing"
    if word_delta > 0:
        return "expanded"
    if word_delta < 0:
        return "trimmed"
    return "unchanged"


def compare_resumes(
    text_before: Optional[str],
    text_after: Optional[str],
    label_before: str = "Before (v1)",
    label_after: str = "After (v2)",
) -> Dict[str, Any]:
    """Compare two resume versions side by side.

    Args:
        text_before: Extracted text from the baseline (v1) resume.
        text_after: Extracted text from the updated (v2) resume.
        label_before: Display name for the baseline resume.
        label_after: Display name for the updated resume.

    Returns:
        Structured comparison dictionary with deltas, skill diffs,
        category breakdown diffs, section diffs, and summary highlights.
    """
    before = analyze_resume_snapshot(text_before, label=label_before)
    after = analyze_resume_snapshot(text_after, label=label_after)

    score_delta = after["score"] - before["score"]
    ats_delta = after["ats_score"] - before["ats_score"]
    word_count_delta = after["word_count"] - before["word_count"]

    before_skills_map = {s.lower(): s for s in before["skills"]}
    after_skills_map = {s.lower(): s for s in after["skills"]}

    gained_skills = sorted(
        [after_skills_map[k] for k in after_skills_map.keys() - before_skills_map.keys()],
        key=str.lower,
    )
    removed_skills = sorted(
        [before_skills_map[k] for k in before_skills_map.keys() - after_skills_map.keys()],
        key=str.lower,
    )
    retained_skills = sorted(
        [after_skills_map[k] for k in after_skills_map.keys() & before_skills_map.keys()],
        key=str.lower,
    )

    breakdown_diffs: List[Dict[str, Any]] = []
    for category, max_score in CATEGORY_MAX_SCORES.items():
        b_val = int(before["breakdown"].get(category, 0))
        a_val = int(after["breakdown"].get(category, 0))
        breakdown_diffs.append({
            "category": category,
            "before": b_val,
            "after": a_val,
            "delta": a_val - b_val,
            "max_score": max_score,
        })

    section_diffs: List[Dict[str, Any]] = []
    for key, display_name in TRACKED_SECTIONS:
        b_sec = before["sections"].get(key, {"present": False, "word_count": 0})
        a_sec = after["sections"].get(key, {"present": False, "word_count": 0})
        word_delta = a_sec["word_count"] - b_sec["word_count"]
        section_diffs.append({
            "section": key,
            "display_name": display_name,
            "before_present": b_sec["present"],
            "after_present": a_sec["present"],
            "before_words": b_sec["word_count"],
            "after_words": a_sec["word_count"],
            "word_delta": word_delta,
            "status": _classify_section_status(b_sec["present"], a_sec["present"], word_delta),
        })

    improvements: List[str] = []
    regressions: List[str] = []

    if score_delta > 0:
        improvements.append(f"Overall resume score increased by +{score_delta} pts.")
    elif score_delta < 0:
        regressions.append(f"Overall resume score decreased by {score_delta} pts.")

    if ats_delta > 0:
        improvements.append(f"ATS readiness score improved by +{ats_delta} pts.")
    elif ats_delta < 0:
        regressions.append(f"ATS readiness score dropped by {ats_delta} pts.")

    if gained_skills:
        improvements.append(f"Added {len(gained_skills)} new skill(s): {', '.join(gained_skills[:6])}.")
    if removed_skills:
        regressions.append(f"Removed {len(removed_skills)} skill(s): {', '.join(removed_skills[:6])}.")

    added_sections = [s["display_name"] for s in section_diffs if s["status"] == "added"]
    if added_sections:
        improvements.append(f"Added missing section(s): {', '.join(added_sections)}.")

    removed_sections = [s["display_name"] for s in section_diffs if s["status"] == "removed"]
    if removed_sections:
        regressions.append(f"Removed section(s): {', '.join(removed_sections)}.")

    if score_delta > 0 or (score_delta == 0 and ats_delta > 0):
        verdict = "improved"
        headline = "Your updated resume is stronger!"
    elif score_delta < 0 or (score_delta == 0 and ats_delta < 0):
        verdict = "regressed"
        headline = "Your updated resume scored lower than the baseline."
    else:
        verdict = "unchanged"
        headline = "Both resume versions scored similarly."

    return {
        "before": before,
        "after": after,
        "score_delta": score_delta,
        "ats_delta": ats_delta,
        "word_count_delta": word_count_delta,
        "skills_diff": {
            "gained": gained_skills,
            "removed": removed_skills,
            "retained": retained_skills,
        },
        "breakdown_diffs": breakdown_diffs,
        "section_diffs": section_diffs,
        "summary": {
            "verdict": verdict,
            "headline": headline,
            "improvements": improvements,
            "regressions": regressions,
        },
    }
