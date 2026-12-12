"""Iterative Resume Version Diff & Optimization Benchmarking Engine (Issue #110)."""

import difflib
from typing import Any, Dict, List, Optional

from analyzer.readability_analyzer import analyze_readability
from analyzer.resume_scorer import calculate_resume_score
from analyzer.skills_extractor import extract_skills


def calculate_score_deltas(
    analysis_a: Dict[str, Any],
    analysis_b: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute exact overall and per-category score deltas (B - A)."""
    score_a = int(analysis_a.get("score", 0) or 0)
    score_b = int(analysis_b.get("score", 0) or 0)
    breakdown_a = analysis_a.get("breakdown") or {}
    breakdown_b = analysis_b.get("breakdown") or {}

    all_categories = list(dict.fromkeys(list(breakdown_a.keys()) + list(breakdown_b.keys())))
    category_deltas: Dict[str, Dict[str, int]] = {}
    for cat in all_categories:
        val_a = int(breakdown_a.get(cat, 0) or 0)
        val_b = int(breakdown_b.get(cat, 0) or 0)
        category_deltas[cat] = {
            "before": val_a,
            "after": val_b,
            "delta": val_b - val_a,
        }

    return {
        "score_before": score_a,
        "score_after": score_b,
        "overall_delta": score_b - score_a,
        "category_deltas": category_deltas,
    }


def diff_skills(
    skills_a: Optional[List[str]],
    skills_b: Optional[List[str]],
) -> Dict[str, List[str]]:
    """Isolate newly added, dropped, and retained skills between Version A and Version B."""
    set_a = {s.strip(): s.strip() for s in (skills_a or []) if s and s.strip()}
    set_b = {s.strip(): s.strip() for s in (skills_b or []) if s and s.strip()}

    lower_a = {k.lower(): v for k, v in set_a.items()}
    lower_b = {k.lower(): v for k, v in set_b.items()}

    added = sorted(v for k, v in lower_b.items() if k not in lower_a)
    dropped = sorted(v for k, v in lower_a.items() if k not in lower_b)
    retained = sorted(v for k, v in lower_b.items() if k in lower_a)

    return {
        "added_skills": added,
        "dropped_skills": dropped,
        "retained_skills": retained,
    }


def detect_resolved_roadmap_tasks(
    roadmap_a: Optional[Dict[str, Any]],
    analysis_b: Dict[str, Any],
) -> Dict[str, Any]:
    """Check which Phase 1/2/3 roadmap tasks from Version A were resolved in Version B."""
    if not roadmap_a:
        return {"resolved_tasks": [], "remaining_tasks": [], "resolved_count": 0}

    breakdown_b = analysis_b.get("breakdown") or {}
    skills_b_lower = {s.lower() for s in (analysis_b.get("skills") or [])}

    resolved: List[Dict[str, str]] = []
    remaining: List[Dict[str, str]] = []

    for phase in roadmap_a.get("phases", []):
        phase_name = phase.get("phase_title") or phase.get("title") or "Phase"
        for task in phase.get("tasks", []):
            title = task.get("title") or task.get("task") or ""
            cat = task.get("category") or ""
            low_title = title.lower()

            is_resolved = False
            if cat and cat in breakdown_b and int(breakdown_b[cat] or 0) > 0:
                # Category gained non-zero points (e.g., Contact, Summary, Projects, Education)
                if "email" in low_title or "phone" in low_title or "contact" in low_title:
                    is_resolved = int(breakdown_b.get("Contact Information", 0) or 0) >= 10
                elif "summary" in low_title:
                    is_resolved = int(breakdown_b.get("Professional Summary", 0) or 0) > 0
                elif "project" in low_title:
                    is_resolved = int(breakdown_b.get("Projects", 0) or 0) > 0
                elif "education" in low_title:
                    is_resolved = int(breakdown_b.get("Education", 0) or 0) > 0
            if not is_resolved:
                for skill in skills_b_lower:
                    if skill in low_title:
                        is_resolved = True
                        break

            entry = {"phase": phase_name, "title": title}
            if is_resolved:
                resolved.append(entry)
            else:
                remaining.append(entry)

    return {
        "resolved_tasks": resolved,
        "remaining_tasks": remaining,
        "resolved_count": len(resolved),
    }


def generate_bullet_diff(text_a: str, text_b: str) -> Dict[str, Any]:
    """Generate structured added/removed/unchanged line diffs via difflib."""
    lines_a = [ln.strip() for ln in (text_a or "").splitlines() if ln.strip()]
    lines_b = [ln.strip() for ln in (text_b or "").splitlines() if ln.strip()]

    added: List[str] = []
    removed: List[str] = []
    unchanged: List[str] = []

    matcher = difflib.SequenceMatcher(None, lines_a, lines_b)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            unchanged.extend(lines_a[i1:i2])
        elif tag == "insert":
            added.extend(lines_b[j1:j2])
        elif tag == "delete":
            removed.extend(lines_a[i1:i2])
        elif tag == "replace":
            removed.extend(lines_a[i1:i2])
            added.extend(lines_b[j1:j2])

    return {
        "added_lines": added,
        "removed_lines": removed,
        "unchanged_count": len(unchanged),
        "added_count": len(added),
        "removed_count": len(removed),
    }


def build_analysis_snapshot(resume_text: str) -> Dict[str, Any]:
    """Build a self-contained analysis snapshot from raw resume text."""
    scored = calculate_resume_score(resume_text)
    skills = extract_skills(resume_text)
    readability = analyze_readability(resume_text)
    return {
        "text": resume_text,
        "score": scored["score"],
        "breakdown": scored["breakdown"],
        "skills": skills,
        "readability": readability,
        "word_count": len((resume_text or "").split()),
    }


def compare_resume_analyses(
    analysis_a: Dict[str, Any],
    analysis_b: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare Version A (baseline) against Version B (revised) and return full diff report."""
    score_diff = calculate_score_deltas(analysis_a, analysis_b)
    skill_diff = diff_skills(analysis_a.get("skills"), analysis_b.get("skills"))
    roadmap_diff = detect_resolved_roadmap_tasks(analysis_a.get("roadmap"), analysis_b)
    text_diff = generate_bullet_diff(analysis_a.get("text", ""), analysis_b.get("text", ""))

    read_a = analysis_a.get("readability") or {}
    read_b = analysis_b.get("readability") or {}
    avg_len_a = float(read_a.get("avg_sentence_length", 0) or 0)
    avg_len_b = float(read_b.get("avg_sentence_length", 0) or 0)
    words_a = int(analysis_a.get("word_count") or len((analysis_a.get("text") or "").split()))
    words_b = int(analysis_b.get("word_count") or len((analysis_b.get("text") or "").split()))

    return {
        **score_diff,
        **skill_diff,
        "roadmap_resolution": roadmap_diff,
        "bullet_diff": text_diff,
        "readability_delta": {
            "word_count_before": words_a,
            "word_count_after": words_b,
            "word_count_delta": words_b - words_a,
            "avg_sentence_length_before": avg_len_a,
            "avg_sentence_length_after": avg_len_b,
            "avg_sentence_length_delta": round(avg_len_b - avg_len_a, 2),
        },
    }
