"""Multi-Role Portfolio Matcher (Issue #86).

Concurrently evaluates a single candidate resume against multiple target job
descriptions (up to 5 roles) and generates:
1. Role Fit Ranking (highest to lowest compatibility score).
2. Comparative Skill Matrix (common vs role-specific skills & coverage).
3. Radar / comparative visualization data.
4. Strategic Role Recommendations (highlighting least upskilling effort & high-ROI skills).
5. Consolidated multi-role PDF report export.
"""

from concurrent.futures import Future, ThreadPoolExecutor, wait
import logging
import math
from queue import Empty, Queue
from threading import Lock, Thread
from time import monotonic
from datetime import date
import re
from typing import Any, Dict, List, Optional, Tuple

from fpdf import FPDF

from analyzer.job_matcher import match_resume_to_job
from analyzer.requirement_groups import outstanding_requirements
from analyzer.embedding_cache import current_cache, embedding_scope
from analyzer.semantic_matcher import get_embedding_model

logger = logging.getLogger(__name__)

MAX_TARGET_ROLES = 5
MAX_JD_CHARS = 20000


def _infer_role_title(jd_text: str, fallback_index: int) -> str:
    """Extract a concise role title from the first line of a job description."""
    for line in jd_text.splitlines():
        clean = re.sub(r"^(?:role|title|position|job title)\s*[:\-]\s*", "", line.strip(), flags=re.IGNORECASE).strip()
        if clean:
            if len(clean) <= 48:
                return clean
            return clean[:45].rstrip() + "..."
    return f"Target Role {fallback_index}"


def _classify_upskilling_effort(missing_count: int) -> str:
    """Map missing skill count to an upskilling effort tier."""
    if missing_count == 0:
        return "Ready Now (Minimal Effort)"
    if missing_count <= 2:
        return "Low Effort (Quick Ramp-Up)"
    if missing_count <= 4:
        return "Moderate Effort"
    return "High Effort"


def _classify_fit_tier(score: int) -> str:
    """Map compatibility percentage to a descriptive fit tier."""
    if score >= 75:
        return "Strong Fit"
    if score >= 55:
        return "Good Fit"
    if score >= 35:
        return "Developing Fit"
    return "Stretch Role"


def _prepare_unique_roles(
    target_roles: List[Any],
    max_roles: int = MAX_TARGET_ROLES,
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Normalize, deduplicate identical JDs, and enforce max role bounds."""
    prepared: List[Dict[str, str]] = []
    duplicate_warnings: List[str] = []
    seen_jd_fingerprints: Dict[str, str] = {}
    used_names: Dict[str, int] = {}

    for idx, entry in enumerate(target_roles or [], start=1):
        if isinstance(entry, dict):
            raw_title = str(entry.get("role_name") or entry.get("title") or "").strip()
            raw_jd = str(entry.get("job_description") or entry.get("jd") or "").strip()
        elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
            raw_title = str(entry[0] or "").strip()
            raw_jd = str(entry[1] or "").strip()
        else:
            raw_title = ""
            raw_jd = str(entry or "").strip()

        if not raw_jd:
            continue

        jd_trimmed = raw_jd[:MAX_JD_CHARS]
        title = raw_title if raw_title else _infer_role_title(jd_trimmed, len(prepared) + 1)

        # Deduplicate identical JDs (normalized whitespace & case)
        fingerprint = re.sub(r"\s+", " ", jd_trimmed).strip().lower()
        if fingerprint in seen_jd_fingerprints:
            existing_title = seen_jd_fingerprints[fingerprint]
            duplicate_warnings.append(
                f"Skipped duplicate job description for '{title}' (identical to '{existing_title}')."
            )
            continue

        # Disambiguate colliding distinct role titles
        base_lower = title.lower()
        if base_lower in used_names:
            used_names[base_lower] += 1
            unique_title = f"{title} ({used_names[base_lower]})"
        else:
            used_names[base_lower] = 1
            unique_title = title

        seen_jd_fingerprints[fingerprint] = unique_title
        prepared.append({
            "role_name": unique_title,
            "job_description": jd_trimmed,
        })

        if len(prepared) >= max_roles:
            break

    return prepared, duplicate_warnings


def _collect_roles(roles, evaluate, workers, timeout_seconds):
    """Bound the whole comparison, including queued roles, by one deadline."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive and finite")
    deadline = monotonic() + timeout_seconds
    pending = Queue()
    outcomes = []
    for role in roles:
        outcome = Future()
        pending.put((role, outcome))
        outcomes.append(outcome)

    def worker():
        while monotonic() < deadline:
            try:
                role, outcome = pending.get_nowait()
            except Empty:
                return
            if not outcome.set_running_or_notify_cancel():
                continue
            try:
                outcome.set_result(evaluate(role))
            except Exception as exc:
                logger.warning("Role evaluation failed (%s)", type(exc).__name__)
                outcome.set_result(None)

    pool = None
    try:
        try:
            pool = ThreadPoolExecutor(max_workers=workers)
            for _ in range(workers):
                pool.submit(worker)
        except RuntimeError:
            # The queue also covers submissions that started before the pool failed.
            logger.warning("Role pool unavailable, starting fallback worker")
            try:
                Thread(target=worker, daemon=True).start()
            except RuntimeError:
                logger.warning("Fallback worker unavailable")
        done, unfinished = wait(outcomes, timeout=max(0, deadline - monotonic()))
        for outcome in unfinished:
            outcome.cancel()
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    results, statuses = [], []
    for role, outcome in zip(roles, outcomes):
        status = {"role_name": role["role_name"]}
        if outcome not in done:
            logger.warning("Role evaluation timed out")
            status.update(status="timeout", message="Evaluation timed out.")
        elif outcome.result() is None:
            status.update(status="failed", message="Evaluation unavailable.")
        else:
            results.append(outcome.result())
            status.update(status="success")
        statuses.append(status)
    return results, statuses


@embedding_scope()
def compare_resume_to_roles(
    found_skills: List[str],
    target_roles: List[Any],
    resume_text: Optional[str] = None,
    resume_sections: Optional[Dict[str, str]] = None,
    max_workers: int = 5,
    timeout_seconds: float = 30.0,
) -> Dict[str, Any]:
    """Compare one resume against multiple target job descriptions concurrently.

    Returns comparative fit ranking, skill matrix (common vs role-specific),
    chart data, strategic upskilling recommendations, and edge-case notes.
    """
    unique_roles, duplicate_warnings = _prepare_unique_roles(target_roles)

    skills_list = list(found_skills or [])
    model_lock = Lock()
    warmed = False

    @embedding_scope(shared=current_cache())
    def _evaluate_single(role_item: Dict[str, str]) -> Dict[str, Any]:
        nonlocal warmed
        with model_lock:
            if not warmed:
                try:
                    get_embedding_model()
                except Exception:
                    logger.warning("Semantic model unavailable during warmup")
                warmed = True
        role_name = role_item["role_name"]
        jd_text = role_item["job_description"]
        match_res = match_resume_to_job(
            skills_list,
            jd_text,
            resume_text=resume_text,
            resume_sections=resume_sections,
        )
        if match_res.get("match_percentage") is None:
            raise ValueError("Missing role score")
        missing = match_res.get("missing_skills") or []
        groups = match_res.get("requirement_groups") or []
        has_choices = bool(match_res.get("has_choices"))
        missing_count = len(missing)
        if has_choices:
            # A single choice label can require several more skills.
            missing_count = sum(
                item.get("remaining", 1) for item in outstanding_requirements(groups)
            )
        overall_pct = int(match_res.get("match_percentage") or 0)
        return {
            "role_name": role_name,
            "match_percentage": overall_pct,
            "keyword_match_percentage": int(match_res.get("keyword_match_percentage") or 0),
            "semantic_match_percentage": match_res.get("semantic_match_percentage"),
            "matching_skills": match_res.get("matching_skills") or [],
            "semantically_related_skills": match_res.get("semantically_related_skills") or [],
            "missing_skills": missing,
            "required_skills": match_res.get("required_skills") or [],
            "requirement_groups": groups,
            "has_choices": has_choices,
            "exact_matching_count": int(match_res.get("exact_matching_count") or 0),
            "total_required": int(match_res.get("total_required") or 0),
            "total_matching": int(match_res.get("total_matching") or 0),
            "fit_tier": _classify_fit_tier(overall_pct),
            "upskilling_effort": _classify_upskilling_effort(missing_count),
            "missing_count": missing_count,
        }

    workers = max(1, min(max_workers, len(unique_roles)))
    raw_results, statuses = _collect_roles(
        unique_roles, _evaluate_single, workers, timeout_seconds
    ) if unique_roles else ([], [])
    unavailable = [entry for entry in statuses if entry["status"] != "success"]
    metadata = {
        "role_statuses": statuses,
        "unavailable_roles": unavailable,
        "total_roles_requested": len(unique_roles),
        "status": ("empty" if not unique_roles else "failed" if not raw_results
                   else "partial" if unavailable else "success"),
    }
    if not raw_results:
        return {
            **metadata,
            "has_roles": False,
            "total_roles_evaluated": 0,
            "ranked_roles": [],
            "skill_matrix": [],
            "common_skills": [],
            "role_specific_skills": {},
            "radar_chart": {"axes": [], "overall_scores": [], "keyword_scores": []},
            "strategic_recommendations": [],
            "best_fit_role": None,
            "least_upskilling_role": None,
            "high_roi_skills": [],
            "duplicate_warnings": duplicate_warnings,
        }

    # Rank from highest compatibility score to lowest (tie-break: keyword match, fewer gaps, title)
    ranked_roles = sorted(
        raw_results,
        key=lambda r: (
            -r["match_percentage"],
            -r["keyword_match_percentage"],
            r["missing_count"],
            r["role_name"].lower(),
        ),
    )
    for rank_idx, role_entry in enumerate(ranked_roles, start=1):
        role_entry["rank"] = rank_idx

    # Build Comparative Skill Matrix (Common vs Role-Specific skills)
    skill_to_roles: Dict[str, set] = {}
    role_skill_status_map: Dict[str, Dict[str, str]] = {}

    for role_entry in ranked_roles:
        r_name = role_entry["role_name"]
        matched_set = {s.lower() for s in role_entry["matching_skills"]}
        semantic_set = {
            item["required_skill"].lower()
            for item in role_entry["semantically_related_skills"]
            if item.get("required_skill")
        }
        status_map: Dict[str, str] = {}
        # Keep the complete skill inventory on the role. In the matrix, show
        # demonstrated alternatives and one row per outstanding choice.
        groups = role_entry["requirement_groups"]
        if groups:
            requirements = role_entry["matching_skills"] + [
                group["gap"] for group in groups if group["remaining"]
            ]
        else:
            requirements = role_entry["required_skills"]
        for req_skill in requirements:
            skill_to_roles.setdefault(req_skill, set()).add(r_name)
            req_low = req_skill.lower()
            if req_low in matched_set:
                status_map[req_skill] = "matched"
            elif req_low in semantic_set:
                status_map[req_skill] = "semantic"
            else:
                status_map[req_skill] = "missing"
        role_skill_status_map[r_name] = status_map

    skill_matrix: List[Dict[str, Any]] = []
    common_skills: List[str] = []
    role_specific_skills: Dict[str, List[str]] = {r["role_name"]: [] for r in ranked_roles}

    for skill_name, demanding_roles in skill_to_roles.items():
        req_count = len(demanding_roles)
        is_common = req_count >= 2
        if is_common:
            common_skills.append(skill_name)
        elif req_count == 1:
            sole_role = next(iter(demanding_roles))
            role_specific_skills[sole_role].append(skill_name)

        per_role = {
            r["role_name"]: role_skill_status_map[r["role_name"]].get(skill_name, "not_required")
            for r in ranked_roles
        }
        skill_matrix.append({
            "skill": skill_name,
            "candidate_has": "matched" in per_role.values(),
            "required_count": req_count,
            "is_common": is_common,
            "role_status": per_role,
        })

    skill_matrix.sort(key=lambda row: (-row["required_count"], not row["candidate_has"], row["skill"].lower()))
    common_skills.sort(key=lambda s: (-len(skill_to_roles[s]), s.lower()))

    # High-ROI upskilling skills: missing skills shared across >= 2 target roles
    high_roi_skills = [
        row["skill"]
        for row in skill_matrix
        if row["is_common"] and not row["candidate_has"]
    ]

    best_fit_role = ranked_roles[0]
    least_upskilling_role = min(
        ranked_roles,
        key=lambda r: (r["missing_count"], -r["match_percentage"], r["role_name"].lower()),
    )

    # Strategic Role Recommendations
    if best_fit_role["has_choices"]:
        coverage = (
            f"{best_fit_role['exact_matching_count']} of {best_fit_role['total_required']} "
            "skill requirements met directly"
        )
    else:
        coverage = (
            f"{best_fit_role['total_matching']}/{best_fit_role['total_required']} "
            "required skills matched"
        )
    strategic_recommendations: List[str] = [
        (
            f"Best Overall Fit: '{best_fit_role['role_name']}' ranks #1 with "
            f"{best_fit_role['match_percentage']}% compatibility ({coverage})."
        )
    ]

    if least_upskilling_role["missing_count"] == 0:
        strategic_recommendations.append(
            f"Least Upskilling Effort: You already satisfy all extracted skill requirements for "
            f"'{least_upskilling_role['role_name']}'."
        )
    else:
        gaps_preview = ", ".join(least_upskilling_role["missing_skills"][:4])
        strategic_recommendations.append(
            f"Least Upskilling Path: '{least_upskilling_role['role_name']}' needs the fewest additions "
            f"({least_upskilling_role['missing_count']} missing skill(s): {gaps_preview})."
        )

    if high_roi_skills:
        strategic_recommendations.append(
            f"High-ROI Upskilling Targets: Learning {', '.join(high_roi_skills[:4])} closes gaps across "
            f"multiple target roles simultaneously."
        )

    if duplicate_warnings:
        strategic_recommendations.extend(duplicate_warnings)

    radar_chart = {
        "axes": [r["role_name"] for r in ranked_roles],
        "overall_scores": [r["match_percentage"] for r in ranked_roles],
        "keyword_scores": [r["keyword_match_percentage"] for r in ranked_roles],
    }

    return {
        **metadata,
        "has_roles": True,
        "total_roles_evaluated": len(ranked_roles),
        "ranked_roles": ranked_roles,
        "skill_matrix": skill_matrix,
        "common_skills": common_skills,
        "role_specific_skills": role_specific_skills,
        "radar_chart": radar_chart,
        "strategic_recommendations": strategic_recommendations,
        "best_fit_role": best_fit_role,
        "least_upskilling_role": least_upskilling_role,
        "high_roi_skills": high_roi_skills,
        "duplicate_warnings": duplicate_warnings,
    }


def _pdf_write(pdf: FPDF, text: str) -> None:
    safe = str(text).encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 6, safe, new_x="LMARGIN", new_y="NEXT")


def build_multi_role_pdf(multi_role_data: Dict[str, Any], resume_score: Optional[int] = None) -> bytes:
    """Export the comparative multi-role portfolio analysis as a consolidated PDF report."""
    pdf = FPDF()
    pdf.add_page()

    purple = (112, 84, 217)
    dark_text = (40, 40, 60)

    pdf.set_fill_color(*purple)
    pdf.rect(0, 0, pdf.w, 30, "F")
    pdf.set_xy(pdf.l_margin, 8)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Multi-Role Portfolio Match Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    subtitle = f"Comparative Role Fit Analysis | Generated on {date.today().strftime('%d %B %Y')}"
    if resume_score is not None:
        subtitle = f"Resume Score: {resume_score}/100 | " + subtitle
    pdf.cell(0, 6, subtitle)
    pdf.set_y(36)
    pdf.set_text_color(*dark_text)

    ranked_roles = multi_role_data.get("ranked_roles") or []

    # 1. Role Fit Ranking
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*purple)
    pdf.cell(0, 8, "Role Fit Ranking", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*purple)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*dark_text)

    for role in multi_role_data.get("unavailable_roles") or []:
        _pdf_write(pdf, f"Excluded from rankings: {role['role_name']} - {role['message']}")

    if not ranked_roles:
        _pdf_write(pdf, "No target roles were evaluated.")
    else:
        for role in ranked_roles:
            coverage_label = "Weighted skill coverage" if role.get("has_choices") else "Keyword"
            sem_str = (
                f", Semantic: {role['semantic_match_percentage']}%"
                if role.get("semantic_match_percentage") is not None
                else ""
            )
            _pdf_write(
                pdf,
                f"#{role['rank']} {role['role_name']} — {role['match_percentage']}% Overall "
                f"({coverage_label}: {role['keyword_match_percentage']}%{sem_str}) | "
                f"{role['fit_tier']} | {role['upskilling_effort']}"
            )
            if role.get("missing_skills"):
                _pdf_write(pdf, "   Missing Skills: " + ", ".join(role["missing_skills"]))

    # 2. Strategic Recommendations
    recs = multi_role_data.get("strategic_recommendations") or []
    if recs:
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(*purple)
        pdf.cell(0, 8, "Strategic Role Recommendations", new_x="LMARGIN", new_y="NEXT")
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(3)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(*dark_text)
        for tip in recs:
            _pdf_write(pdf, "- " + tip)

    # 3. Comparative Skill Matrix Summary
    matrix = multi_role_data.get("skill_matrix") or []
    if matrix:
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(*purple)
        pdf.cell(0, 8, "Comparative Skill Matrix", new_x="LMARGIN", new_y="NEXT")
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(3)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*dark_text)
        for row in matrix[:25]:
            tag = "Common" if row.get("is_common") else "Role-Specific"
            status_parts = [
                f"{r_name}: {st}"
                for r_name, st in (row.get("role_status") or {}).items()
                if st != "not_required"
            ]
            _pdf_write(
                pdf,
                f"{row['skill']} [{tag}] ({'Have' if row.get('candidate_has') else 'Gap'}) -> "
                + "; ".join(status_parts),
            )

    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(120, 120, 140)
    _pdf_write(
        pdf,
        "Generated by AI Resume Analyzer Multi-Role Portfolio Matcher. "
        "Scores reflect skill overlap and semantic alignment, not hiring guarantees.",
    )

    return bytes(pdf.output())
