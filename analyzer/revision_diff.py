"""Resume Revision Diff Engine & Compatibility Score Delta Simulator (Issue #163).

Compares a baseline resume (v1) against a revised resume (v2), optionally
against a target job description, and computes deterministic score, ATS,
job-match, skill/keyword, and section-level line diffs without mutating inputs.
"""

from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set, Tuple

from analyzer.ats_checker import analyze_ats
from analyzer.job_matcher import (
    JOB_SKILLS,
    SKILL_ALIASES,
    extract_job_skills,
    match_resume_to_job,
)
from analyzer.keyword_analyzer import analyze_keywords
from analyzer.resume_scorer import calculate_resume_score
from analyzer.section_detector import extract_sections
from analyzer.skills_extractor import extract_skills

SECTION_TITLES: Dict[str, str] = {
    "contact_info": "Contact Information",
    "summary": "Professional Summary",
    "objective": "Objective",
    "education": "Education",
    "experience": "Work Experience",
    "skills": "Skills",
    "projects": "Projects",
    "certifications": "Certifications",
    "achievements": "Achievements",
    "languages": "Languages",
    "interests": "Interests",
    "publications": "Publications",
    "internships": "Internships",
}

DEFAULT_SCORE_CATEGORIES = [
    "Contact Information",
    "Professional Summary",
    "Technical Skills",
    "Education",
    "Experience",
    "Projects",
    "Readability",
]

DEFAULT_ATS_CATEGORIES: Dict[str, int] = {
    "Sections": 35,
    "Contact Details": 15,
    "Formatting & Readability": 25,
    "Keyword Usage": 25,
}


def _normalize_text(value: Optional[str]) -> str:
    """Return a safe string copy without mutating the caller's value."""
    if value is None:
        return ""
    return str(value)


def _compute_fast_jd_match(
    resume_skills: List[str],
    job_description: str,
) -> Dict[str, Any]:
    """Compute canonical JD keyword overlap without loading heavy embedding models."""
    jd_clean = (job_description or "").strip()
    if not jd_clean:
        return {
            "has_job_description": False,
            "required_skills": [],
            "matching_skills": [],
            "missing_skills": [],
            "match_percentage": 0,
        }

    required = extract_job_skills(jd_clean)
    resume_canonical: Set[str] = set()
    for skill in resume_skills:
        cleaned = skill.strip()
        if not cleaned:
            continue
        canonical = SKILL_ALIASES.get(cleaned.lower(), cleaned)
        matched_title = next(
            (js for js in JOB_SKILLS if js.lower() == canonical.lower()),
            canonical,
        )
        resume_canonical.add(matched_title.lower())

    matching: List[str] = []
    missing: List[str] = []
    for req in required:
        if req.lower() in resume_canonical:
            matching.append(req)
        else:
            missing.append(req)

    total_required = len(required)
    match_pct = round((len(matching) / total_required) * 100) if total_required > 0 else 0

    return {
        "has_job_description": True,
        "required_skills": required,
        "matching_skills": matching,
        "missing_skills": missing,
        "match_percentage": match_pct,
    }


def evaluate_resume_snapshot(
    resume_text: Optional[str],
    job_description: Optional[str] = "",
    include_semantic: bool = False,
) -> Dict[str, Any]:
    """Evaluate all analysis dimensions for a single resume draft safely."""
    raw = _normalize_text(resume_text)
    jd = _normalize_text(job_description).strip()
    has_jd = bool(jd)

    if not raw.strip():
        return {
            "is_empty": True,
            "word_count": 0,
            "resume_score": 0,
            "score_breakdown": {cat: 0 for cat in DEFAULT_SCORE_CATEGORIES},
            "ats_score": 0,
            "ats_breakdown": {
                cat: {"score": 0, "max": max_pts}
                for cat, max_pts in DEFAULT_ATS_CATEGORIES.items()
            },
            "skills": [],
            "keywords": [],
            "sections": {},
            "has_job_description": has_jd,
            "jd_match_percentage": 0,
            "jd_matching_skills": [],
            "jd_missing_skills": extract_job_skills(jd) if has_jd else [],
            "jd_required_skills": extract_job_skills(jd) if has_jd else [],
        }

    skills = extract_skills(raw)
    sections = extract_sections(raw)
    score_data = calculate_resume_score(raw)
    ats_data = analyze_ats(raw, skills)
    keyword_data = analyze_keywords(raw, jd)

    if not has_jd:
        jd_data = {
            "has_job_description": False,
            "match_percentage": 0,
            "matching_skills": [],
            "missing_skills": [],
            "required_skills": [],
        }
    elif include_semantic:
        jd_data = match_resume_to_job(
            skills,
            jd,
            resume_text=raw,
            resume_sections=sections,
        )
    else:
        jd_data = _compute_fast_jd_match(skills, jd)

    return {
        "is_empty": False,
        "word_count": score_data.get("word_count", len(raw.split())),
        "resume_score": score_data.get("score", 0),
        "score_breakdown": dict(score_data.get("breakdown", {})),
        "ats_score": ats_data.get("score", 0),
        "ats_breakdown": {
            cat: {"score": info.get("score", 0), "max": info.get("max", DEFAULT_ATS_CATEGORIES.get(cat, 0))}
            for cat, info in ats_data.get("breakdown", {}).items()
        },
        "skills": list(skills),
        "keywords": [entry["keyword"] for entry in keyword_data.get("keywords", [])],
        "sections": dict(sections),
        "has_job_description": has_jd,
        "jd_match_percentage": jd_data.get("match_percentage", 0),
        "jd_matching_skills": list(jd_data.get("matching_skills", [])),
        "jd_missing_skills": list(jd_data.get("missing_skills", [])),
        "jd_required_skills": list(jd_data.get("required_skills", [])),
    }


def _diff_line_lists(v1_lines: List[str], v2_lines: List[str]) -> Dict[str, Any]:
    """Compute added, removed, and structured diff lines between two line lists."""
    matcher = SequenceMatcher(None, v1_lines, v2_lines)
    added_lines: List[str] = []
    removed_lines: List[str] = []
    diff_lines: List[Dict[str, str]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for line in v1_lines[i1:i2]:
                diff_lines.append({"type": "equal", "text": line})
        elif tag in ("replace", "delete"):
            for line in v1_lines[i1:i2]:
                removed_lines.append(line)
                diff_lines.append({"type": "removed", "text": line})
            if tag == "replace":
                for line in v2_lines[j1:j2]:
                    added_lines.append(line)
                    diff_lines.append({"type": "added", "text": line})
        elif tag == "insert":
            for line in v2_lines[j1:j2]:
                added_lines.append(line)
                diff_lines.append({"type": "added", "text": line})

    return {
        "added_lines": added_lines,
        "removed_lines": removed_lines,
        "diff_lines": diff_lines,
        "has_changes": bool(added_lines or removed_lines),
    }


def compute_section_line_diffs(
    v1_text: Optional[str],
    v2_text: Optional[str],
    v1_sections: Optional[Dict[str, str]] = None,
    v2_sections: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Compute section-by-section line additions and removals between two drafts."""
    s1 = _normalize_text(v1_text)
    s2 = _normalize_text(v2_text)

    if s1.strip() == s2.strip():
        return {
            "changed_sections": {},
            "sections_changed_count": 0,
            "total_added_lines": 0,
            "total_removed_lines": 0,
            "overall_line_diff": {"added_lines": [], "removed_lines": [], "diff_lines": [], "has_changes": False},
        }

    sec1 = v1_sections if v1_sections is not None else extract_sections(s1)
    sec2 = v2_sections if v2_sections is not None else extract_sections(s2)

    changed_sections: Dict[str, Dict[str, Any]] = {}
    total_added = 0
    total_removed = 0

    for key, title in SECTION_TITLES.items():
        text1 = (sec1.get(key) or "").strip()
        text2 = (sec2.get(key) or "").strip()
        if not text1 and not text2:
            continue

        lines1 = [line.rstrip() for line in text1.splitlines() if line.strip()]
        lines2 = [line.rstrip() for line in text2.splitlines() if line.strip()]
        line_diff = _diff_line_lists(lines1, lines2)

        if line_diff["has_changes"]:
            total_added += len(line_diff["added_lines"])
            total_removed += len(line_diff["removed_lines"])
            changed_sections[key] = {
                "title": title,
                "added_lines": line_diff["added_lines"],
                "removed_lines": line_diff["removed_lines"],
                "diff_lines": line_diff["diff_lines"],
                "v1_line_count": len(lines1),
                "v2_line_count": len(lines2),
            }

    raw_lines1 = [line.rstrip() for line in s1.splitlines() if line.strip()]
    raw_lines2 = [line.rstrip() for line in s2.splitlines() if line.strip()]
    overall_diff = _diff_line_lists(raw_lines1, raw_lines2)

    return {
        "changed_sections": changed_sections,
        "sections_changed_count": len(changed_sections),
        "total_added_lines": total_added if changed_sections else len(overall_diff["added_lines"]),
        "total_removed_lines": total_removed if changed_sections else len(overall_diff["removed_lines"]),
        "overall_line_diff": overall_diff,
    }


def _diff_term_sets(v1_terms: List[str], v2_terms: List[str]) -> Tuple[List[str], List[str], List[str]]:
    """Return (added, removed, retained) preserving original display order."""
    v1_lower = {term.lower() for term in v1_terms}
    v2_lower = {term.lower() for term in v2_terms}

    added = [term for term in v2_terms if term.lower() not in v1_lower]
    removed = [term for term in v1_terms if term.lower() not in v2_lower]
    retained = [term for term in v2_terms if term.lower() in v1_lower]
    return added, removed, retained


def compare_resume_revisions(
    v1_text: Optional[str],
    v2_text: Optional[str],
    job_description: Optional[str] = "",
    include_semantic: bool = False,
) -> Dict[str, Any]:
    """Compare baseline (v1) vs revised (v2) resume and return full delta diagnostics."""
    s1 = _normalize_text(v1_text)
    s2 = _normalize_text(v2_text)
    jd = _normalize_text(job_description).strip()

    v1 = evaluate_resume_snapshot(s1, job_description=jd, include_semantic=include_semantic)
    v2 = evaluate_resume_snapshot(s2, job_description=jd, include_semantic=include_semantic)

    is_identical = s1.strip() == s2.strip()
    both_empty = v1["is_empty"] and v2["is_empty"]
    has_jd = bool(jd)

    # Overall metric deltas
    score_delta = v2["resume_score"] - v1["resume_score"]
    ats_delta = v2["ats_score"] - v1["ats_score"]
    jd_delta = (v2["jd_match_percentage"] - v1["jd_match_percentage"]) if has_jd else 0
    word_delta = v2["word_count"] - v1["word_count"]

    # Score breakdown deltas
    score_categories = list(dict.fromkeys(
        list(v1["score_breakdown"].keys()) + list(v2["score_breakdown"].keys())
    ))
    score_breakdown_deltas: Dict[str, Dict[str, int]] = {}
    for cat in score_categories:
        val1 = v1["score_breakdown"].get(cat, 0)
        val2 = v2["score_breakdown"].get(cat, 0)
        score_breakdown_deltas[cat] = {"v1": val1, "v2": val2, "delta": val2 - val1}

    # ATS breakdown deltas
    ats_breakdown_deltas: Dict[str, Dict[str, int]] = {}
    for cat, max_pts in DEFAULT_ATS_CATEGORIES.items():
        val1 = v1["ats_breakdown"].get(cat, {}).get("score", 0)
        val2 = v2["ats_breakdown"].get(cat, {}).get("score", 0)
        ats_breakdown_deltas[cat] = {
            "v1": val1,
            "v2": val2,
            "max": max_pts,
            "delta": val2 - val1,
        }

    # Skill & keyword deltas
    added_skills, removed_skills, retained_skills = _diff_term_sets(v1["skills"], v2["skills"])
    added_keywords, removed_keywords, retained_keywords = _diff_term_sets(v1["keywords"], v2["keywords"])

    if has_jd:
        newly_matched_jd, dropped_jd, still_matched_jd = _diff_term_sets(
            v1["jd_matching_skills"], v2["jd_matching_skills"]
        )
    else:
        newly_matched_jd, dropped_jd, still_matched_jd = [], [], []

    section_diffs = compute_section_line_diffs(
        s1,
        s2,
        v1_sections=v1["sections"],
        v2_sections=v2["sections"],
    )

    warnings: List[str] = []
    impact_summary: List[str] = []

    if both_empty:
        impact_summary.append("Provide baseline (v1) and revised (v2) resume content to compare deltas.")
    elif is_identical:
        impact_summary.append("Both resume revisions are identical (0 score, ATS, and skill delta).")
    else:
        if score_delta > 0:
            impact_summary.append(f"Overall Resume Score improved by +{score_delta} points ({v1['resume_score']} -> {v2['resume_score']}).")
        elif score_delta < 0:
            impact_summary.append(f"Overall Resume Score decreased by {score_delta} points ({v1['resume_score']} -> {v2['resume_score']}).")
        else:
            impact_summary.append(f"Overall Resume Score remained unchanged at {v2['resume_score']}.")

        if ats_delta > 0:
            impact_summary.append(f"ATS Compatibility improved by +{ats_delta}% ({v1['ats_score']}% -> {v2['ats_score']}%).")
        elif ats_delta < 0:
            impact_summary.append(f"ATS Compatibility dropped by {ats_delta}% ({v1['ats_score']}% -> {v2['ats_score']}%).")

        if has_jd:
            if jd_delta > 0:
                impact_summary.append(f"Job Match alignment increased by +{jd_delta}% ({v1['jd_match_percentage']}% -> {v2['jd_match_percentage']}%).")
            elif jd_delta < 0:
                impact_summary.append(f"Job Match alignment dropped by {jd_delta}% ({v1['jd_match_percentage']}% -> {v2['jd_match_percentage']}%).")

        if removed_skills:
            warnings.append(
                f"Removed skill(s) detected in v2: {', '.join(removed_skills)}."
            )
        if dropped_jd:
            warnings.append(
                f"Target job requirement(s) lost in v2: {', '.join(dropped_jd)}."
            )

    return {
        "is_identical": is_identical,
        "both_empty": both_empty,
        "has_job_description": has_jd,
        "v1_summary": {
            "is_empty": v1["is_empty"],
            "word_count": v1["word_count"],
            "resume_score": v1["resume_score"],
            "ats_score": v1["ats_score"],
            "jd_match_percentage": v1["jd_match_percentage"],
            "skill_count": len(v1["skills"]),
        },
        "v2_summary": {
            "is_empty": v2["is_empty"],
            "word_count": v2["word_count"],
            "resume_score": v2["resume_score"],
            "ats_score": v2["ats_score"],
            "jd_match_percentage": v2["jd_match_percentage"],
            "skill_count": len(v2["skills"]),
        },
        "deltas": {
            "resume_score": {"v1": v1["resume_score"], "v2": v2["resume_score"], "delta": score_delta},
            "ats_score": {"v1": v1["ats_score"], "v2": v2["ats_score"], "delta": ats_delta},
            "jd_match_percentage": {
                "v1": v1["jd_match_percentage"],
                "v2": v2["jd_match_percentage"],
                "delta": jd_delta,
                "enabled": has_jd,
            },
            "word_count": {"v1": v1["word_count"], "v2": v2["word_count"], "delta": word_delta},
            "score_breakdown": score_breakdown_deltas,
            "ats_breakdown": ats_breakdown_deltas,
        },
        "skills_diff": {
            "added": added_skills,
            "removed": removed_skills,
            "retained": retained_skills,
        },
        "keywords_diff": {
            "added": added_keywords,
            "removed": removed_keywords,
            "retained": retained_keywords,
        },
        "jd_skills_diff": {
            "newly_matched": newly_matched_jd,
            "dropped": dropped_jd,
            "still_matched": still_matched_jd,
            "v2_missing": v2["jd_missing_skills"],
        },
        "section_diffs": section_diffs,
        "impact_summary": impact_summary,
        "warnings": warnings,
    }
