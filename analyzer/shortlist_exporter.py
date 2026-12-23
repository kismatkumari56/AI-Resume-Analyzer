"""Multi-Candidate Comparative Ranking & Shortlist Report Exporter (Issue #144).

Ranks multiple analyzed candidate resumes for a target role, computes
comparative cohort percentiles, highlights top strengths and skill gaps,
and exports shortlist reports in CSV, JSON, and PDF formats.
"""

import csv
from datetime import date
import io
import json
from typing import Any, Dict, List, Optional, Tuple, Union

from fpdf import FPDF

PURPLE = (112, 84, 217)
DARK_TEXT = (40, 40, 60)

CSV_COLUMNS = [
    "Rank",
    "Candidate Name",
    "Overall Fit Score",
    "Percentile",
    "Resume Score",
    "Job Match %",
    "ATS Score",
    "Matched Skills Count",
    "Missing Skills Count",
    "Top Strengths",
    "Skill Gaps",
    "Shortlist Status",
]


def _dedupe_str_list(items: Any) -> List[str]:
    if not items or not isinstance(items, (list, tuple, set)):
        return []
    seen = set()
    result: List[str] = []
    for item in items:
        val = str(item).strip()
        if val and val.lower() not in seen:
            seen.add(val.lower())
            result.append(val)
    return result


def _clamp_score(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return round(max(0.0, min(100.0, num)), 1)


def _normalize_candidate(raw: Dict[str, Any], index: int) -> Dict[str, Any]:
    """Normalize flat or /analyze-shaped candidate records into a unified shortlist row."""
    if not isinstance(raw, dict):
        raise ValueError("Each candidate entry must be a dictionary.")

    candidate_id = str(raw.get("candidate_id") or raw.get("id") or f"candidate-{index}").strip()
    candidate_name = str(
        raw.get("candidate_name") or raw.get("name") or f"Candidate {index}"
    ).strip()

    job_match = raw.get("job_match") if isinstance(raw.get("job_match"), dict) else {}
    ats_result = raw.get("ats_result") if isinstance(raw.get("ats_result"), dict) else {}

    resume_score = _clamp_score(
        raw.get("resume_score", raw.get("score", 0.0)),
        default=0.0,
    )

    has_jd = bool(
        job_match.get("has_job_description")
        or raw.get("match_percentage") is not None
        or raw.get("job_match_score") is not None
        or raw.get("missing_skills") is not None
    )

    raw_match = raw.get(
        "job_match_score",
        raw.get("match_percentage", job_match.get("match_percentage", 0.0)),
    )
    job_match_score = _clamp_score(raw_match, default=0.0)

    raw_ats = raw.get("ats_score", ats_result.get("score"))
    ats_score = _clamp_score(raw_ats) if raw_ats is not None else None

    # Compute overall fit score when not explicitly supplied
    explicit_fit = raw.get("overall_fit_score", raw.get("fit_score"))
    if explicit_fit is not None:
        overall_fit_score = _clamp_score(explicit_fit)
    elif has_jd:
        overall_fit_score = round(0.65 * job_match_score + 0.35 * resume_score, 1)
    else:
        overall_fit_score = resume_score

    matching_skills = _dedupe_str_list(
        raw.get("matching_skills")
        or raw.get("matched_skills")
        or job_match.get("matching_skills")
        or raw.get("skills")
    )
    missing_skills = _dedupe_str_list(
        raw.get("missing_skills")
        or raw.get("skill_gaps")
        or job_match.get("missing_skills")
    )

    explicit_strengths = _dedupe_str_list(raw.get("top_strengths") or raw.get("strengths"))
    if explicit_strengths:
        top_strengths = explicit_strengths
    else:
        top_strengths = list(matching_skills[:5])
        if resume_score >= 80:
            top_strengths.append(f"Strong Resume Quality ({resume_score}/100)")
        if ats_score is not None and ats_score >= 80:
            top_strengths.append(f"High ATS Readiness ({ats_score}/100)")

    return {
        "candidate_id": candidate_id,
        "candidate_name": candidate_name,
        "overall_fit_score": overall_fit_score,
        "job_match_score": job_match_score,
        "resume_score": resume_score,
        "ats_score": ats_score,
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "matched_count": len(matching_skills),
        "missing_count": len(missing_skills),
        "top_strengths": top_strengths,
    }


def _shortlist_status(score: float) -> str:
    if score >= 80.0:
        return "Strong Shortlist"
    if score >= 60.0:
        return "Shortlist / Interview"
    if score >= 40.0:
        return "Hold / Review"
    return "Not Recommended"


def rank_candidates(
    candidates: Optional[List[Dict[str, Any]]],
    target_role: str = "",
) -> Dict[str, Any]:
    """Rank analyzed candidate results deterministically and compute comparative percentiles.

    Tie-breaking order (descending fit unless noted):
    1. overall_fit_score (higher better)
    2. job_match_score (higher better)
    3. resume_score (higher better)
    4. missing_count (fewer missing skills better)
    5. matched_count (more matched skills better)
    6. candidate_name (ascending alphabetical order)
    """
    role_label = (target_role or "").strip() or "Target Role"
    if not candidates:
        return {
            "target_role": role_label,
            "total_candidates": 0,
            "average_fit_score": 0.0,
            "top_candidate": None,
            "ranked_candidates": [],
        }

    normalized = [
        _normalize_candidate(item, idx)
        for idx, item in enumerate(candidates, start=1)
    ]

    ranked = sorted(
        normalized,
        key=lambda c: (
            -c["overall_fit_score"],
            -c["job_match_score"],
            -c["resume_score"],
            c["missing_count"],
            -c["matched_count"],
            c["candidate_name"].lower(),
            c["candidate_id"].lower(),
        ),
    )

    total = len(ranked)
    scores_all = [c["overall_fit_score"] for c in ranked]

    for pos, cand in enumerate(ranked, start=1):
        cand["rank"] = pos
        score = cand["overall_fit_score"]
        below_or_equal = sum(1 for s in scores_all if s <= score)
        cand["percentile"] = round((below_or_equal / total) * 100, 1)
        cand["shortlist_status"] = _shortlist_status(score)

    avg_fit = round(sum(scores_all) / total, 1)

    return {
        "target_role": role_label,
        "total_candidates": total,
        "average_fit_score": avg_fit,
        "top_candidate": ranked[0],
        "ranked_candidates": ranked,
    }


def export_shortlist_csv(shortlist_data: Dict[str, Any]) -> str:
    """Export ranked candidate shortlist as a clean CSV string."""
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=CSV_COLUMNS)
    writer.writeheader()

    for cand in shortlist_data.get("ranked_candidates") or []:
        writer.writerow({
            "Rank": cand.get("rank", ""),
            "Candidate Name": cand.get("candidate_name", ""),
            "Overall Fit Score": cand.get("overall_fit_score", 0.0),
            "Percentile": cand.get("percentile", 0.0),
            "Resume Score": cand.get("resume_score", 0.0),
            "Job Match %": cand.get("job_match_score", 0.0),
            "ATS Score": cand.get("ats_score") if cand.get("ats_score") is not None else "N/A",
            "Matched Skills Count": cand.get("matched_count", 0),
            "Missing Skills Count": cand.get("missing_count", 0),
            "Top Strengths": "; ".join(cand.get("top_strengths") or []),
            "Skill Gaps": "; ".join(cand.get("missing_skills") or []),
            "Shortlist Status": cand.get("shortlist_status", ""),
        })

    return output.getvalue()


def export_shortlist_json(shortlist_data: Dict[str, Any]) -> str:
    """Export ranked candidate shortlist bundle as formatted JSON string."""
    return json.dumps(shortlist_data, indent=2, ensure_ascii=False)


def _pdf_write(pdf: FPDF, text: str) -> None:
    safe = str(text).encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 6, safe, new_x="LMARGIN", new_y="NEXT")


def export_shortlist_pdf(shortlist_data: Dict[str, Any]) -> bytes:
    """Export ranked candidate shortlist as a clean PDF summary report."""
    pdf = FPDF()
    pdf.add_page()

    # Header banner
    pdf.set_fill_color(*PURPLE)
    pdf.rect(0, 0, pdf.w, 30, "F")
    pdf.set_xy(pdf.l_margin, 8)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Candidate Shortlist & Ranking Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    role_title = shortlist_data.get("target_role", "Target Role")
    total_c = shortlist_data.get("total_candidates", 0)
    avg_fit = shortlist_data.get("average_fit_score", 0.0)
    pdf.cell(
        0,
        6,
        f"Role: {role_title} | Candidates: {total_c} | Avg Fit: {avg_fit}% | {date.today().strftime('%d %B %Y')}",
    )
    pdf.set_y(36)
    pdf.set_text_color(*DARK_TEXT)

    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*PURPLE)
    pdf.cell(0, 8, "Ranked Shortlist Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*PURPLE)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(*DARK_TEXT)

    ranked = shortlist_data.get("ranked_candidates") or []
    if not ranked:
        _pdf_write(pdf, "No candidates available in shortlist.")
    else:
        for cand in ranked:
            pdf.set_font("Helvetica", "B", 11)
            _pdf_write(
                pdf,
                f"#{cand['rank']} {cand['candidate_name']} - "
                f"Fit: {cand['overall_fit_score']}% (Percentile: {cand['percentile']}%) | "
                f"{cand['shortlist_status']}",
            )
            pdf.set_font("Helvetica", "", 10)
            ats_part = f", ATS: {cand['ats_score']}%" if cand.get("ats_score") is not None else ""
            _pdf_write(
                pdf,
                f"   Scores -> Job Match: {cand['job_match_score']}%, Resume Score: {cand['resume_score']}/100{ats_part}",
            )
            strengths = ", ".join(cand.get("top_strengths") or []) or "None noted"
            gaps = ", ".join(cand.get("missing_skills") or []) or "None"
            _pdf_write(pdf, f"   Top Strengths: {strengths}")
            _pdf_write(pdf, f"   Skill Gaps: {gaps}")
            pdf.ln(2)

    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(120, 120, 140)
    _pdf_write(
        pdf,
        "Generated by AI Resume Analyzer Shortlist Exporter. Scores assist screening and are not automated hiring decisions.",
    )

    return bytes(pdf.output())


def export_shortlist(
    data: Union[List[Dict[str, Any]], Dict[str, Any]],
    fmt: str = "csv",
    target_role: str = "",
) -> Tuple[bytes, str, str]:
    """Rank (if raw list provided) and export shortlist in CSV, JSON, or PDF format.

    Returns (content_bytes, mimetype, download_filename).
    Raises ValueError on invalid format or invalid payload.
    """
    if isinstance(data, list):
        shortlist = rank_candidates(data, target_role=target_role)
    elif isinstance(data, dict) and "ranked_candidates" in data:
        shortlist = data
    else:
        raise ValueError("Expected candidate list or ranked shortlist bundle.")

    fmt_clean = (fmt or "").strip().lower().lstrip(".")
    if fmt_clean == "csv":
        return (
            export_shortlist_csv(shortlist).encode("utf-8"),
            "text/csv; charset=utf-8",
            "candidate-shortlist.csv",
        )
    if fmt_clean == "json":
        return (
            export_shortlist_json(shortlist).encode("utf-8"),
            "application/json; charset=utf-8",
            "candidate-shortlist.json",
        )
    if fmt_clean == "pdf":
        return (
            export_shortlist_pdf(shortlist),
            "application/pdf",
            "candidate-shortlist.pdf",
        )

    raise ValueError(f"Unsupported shortlist export format: {fmt!r}")
