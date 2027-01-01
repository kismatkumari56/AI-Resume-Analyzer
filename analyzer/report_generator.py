"""Builds downloadable analysis reports (PDF and TXT)."""

from datetime import date

from fpdf import FPDF

from analyzer.resume_scorer import CATEGORY_MAX_SCORES as MAX_MARKS

PURPLE = (112, 84, 217)
TEXT = (40, 40, 60)

def _report_profile(data):
    profile = data.get("scoring_profile") or data.get("calibration") or {}
    if not isinstance(profile, dict):
        return None, MAX_MARKS
    weights = profile.get("weights")
    if not isinstance(weights, dict) or set(weights) != set(MAX_MARKS) or not all(
        type(n) is int and n > 0 for n in weights.values()
    ) or sum(weights.values()) != 100:
        return None, MAX_MARKS
    label = profile.get("label") or profile.get("profile_label") or "Selected"
    version = profile.get("version")
    suffix = f" (rules v{version})" if version else ""
    return f"Scoring profile: {label}{suffix}", weights


def _criteria(data):
    formulas = data.get("category_formulas")
    if isinstance(formulas, dict):
        for name in MAX_MARKS:
            if isinstance(formulas.get(name), str):
                yield f"{name}: {formulas[name]}"


def _write(pdf, text):
    # The built-in PDF font only knows Latin-1 characters, others become "?"
    text = str(text).encode("latin-1", "replace").decode("latin-1")
    pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")


def _heading(pdf, title):
    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(*PURPLE)
    pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(*PURPLE)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(*TEXT)


def _score_section(pdf, data):
    _heading(pdf, "Overall Resume Score")
    pdf.set_font("Helvetica", "B", 26)
    pdf.cell(0, 14, f"{data.get('score', 0)} / 100", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)

    label, limits = _report_profile(data)
    if label:
        _write(pdf, label)
    for name, marks in data.get("breakdown", {}).items():
        top = max(1, limits.get(name, 10))
        marks = max(0, marks or 0)
        pdf.cell(60, 7, name)
        x, y = pdf.get_x(), pdf.get_y() + 2
        pdf.set_fill_color(230, 226, 245)
        pdf.rect(x, y, 80, 3, "F")                              # empty bar
        pdf.set_fill_color(*PURPLE)
        pdf.rect(x, y, 80 * min(marks / top, 1), 3, "F")        # filled part
        pdf.set_x(x + 85)
        pdf.cell(0, 7, f"{marks} / {top}", new_x="LMARGIN", new_y="NEXT")


def build_report(data):
    """Return the report as PDF bytes. Optional parts are skipped if missing."""
    pdf = FPDF()
    pdf.add_page()

    # Title band
    pdf.set_fill_color(*PURPLE)
    pdf.rect(0, 0, pdf.w, 30, "F")
    pdf.set_xy(pdf.l_margin, 8)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 10, "Resume Analysis Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, "Generated on " + date.today().strftime("%d %B %Y"))
    pdf.set_y(34)
    pdf.set_text_color(*TEXT)

    _score_section(pdf, data)
    for criterion in _criteria(data):
        _write(pdf, criterion)

    _heading(pdf, "Skills Detected")
    _write(pdf, ", ".join(data.get("skills", [])) or "No matching skills detected.")

    _heading(pdf, "Suggestions")
    for tip in data.get("suggestions", []):
        _write(pdf, "- " + tip)

    match = data.get("job_match") or {}
    if match.get("has_job_description"):
        _heading(pdf, "Job Description Match")
        _write(pdf, f"{match.get('match_percentage', 0)}% match: "
                    f"{match.get('total_matching', 0)} of "
                    f"{match.get('total_required', 0)} required skills found.")
        _write(pdf, "Matching skills: " + (", ".join(match.get("matching_skills", [])) or "None"))
        if match.get("semantically_related_skills"):
            semantic_items = [
                f"{s['required_skill']} (~ {s['matched_skill']}, {s.get('similarity', 0)}%)"
                for s in match["semantically_related_skills"]
            ]
            _write(pdf, "Semantically related skills: " + ", ".join(semantic_items))
        _write(pdf, "Missing skills: " + (", ".join(match.get("missing_skills", [])) or "None"))

    impact = data.get("impact_analysis") or {}
    if impact.get("total_bullets"):
        _heading(pdf, "Quantifiable Impact & Achievement Analysis")
        _write(
            pdf,
            f"Impact Score: {impact.get('overall_impact_score', 0)}/100 | "
            f"Impact Density: {impact.get('impact_density_ratio', 0)}% "
            f"({impact.get('quantified_bullets', 0)}/{impact.get('total_bullets', 0)} bullets quantified)"
        )
        tiers = impact.get("tier_counts") or {}
        _write(
            pdf,
            f"Strong XYZ/STAR: {tiers.get('Strong XYZ / STAR', 0)} | "
            f"Partial: {tiers.get('Partial / Semi-Quantified', 0)} | "
            f"Passive: {tiers.get('Passive / Duty-Based', 0)}"
        )

    seniority = data.get("seniority_analysis") or {}
    if seniority.get("entries_count"):
        _heading(pdf, "Career Seniority & Experience Summary")
        _write(
            pdf,
            f"Seniority Tier: {seniority.get('seniority_tier', 'N/A')} | "
            f"Net Experience: {seniority.get('net_formatted', '0 mos')} "
            f"(Full-Time: {seniority.get('full_time_formatted', '0 mos')}, "
            f"Internships: {seniority.get('internship_formatted', '0 mos')})"
        )
        _write(
            pdf,
            f"Career Velocity Score: {seniority.get('career_velocity_score', 0)}/100 | "
            f"Promotions Detected: {len(seniority.get('promotions', []))} | "
            f"Gaps (>6 mos): {len(seniority.get('employment_gaps', []))}"
        )

    ats_sim = data.get("ats_simulation") or {}
    if ats_sim and "fidelity_score" in ats_sim:
        _heading(pdf, "ATS Parser Fidelity Simulation")
        _write(
            pdf,
            f"Fidelity Score: {ats_sim.get('fidelity_score', 0)}/100 "
            f"({ats_sim.get('fidelity_rating', 'N/A')}) | "
            f"Mode: {ats_sim.get('source_mode', 'text_fallback')}"
        )
        glyphs = ats_sim.get("glyph_audit") or {}
        _write(
            pdf,
            f"Column Interleaving: {'Yes' if (ats_sim.get('column_interleaving') or {}).get('detected') else 'No'} | "
            f"Header/Footer Traps: {len((ats_sim.get('header_footer_traps') or {}).get('trapped_contacts', []))} | "
            f"Ligatures/Glyph Issues: {glyphs.get('total_issues', 0)}"
        )
        for rec in (ats_sim.get("recommendations") or [])[:4]:
            _write(pdf, "- " + rec)

    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(120, 120, 140)
    _write(pdf, "Generated by AI Resume Analyzer. Scores and matches are based "
                "only on the text of your resume.")

    return bytes(pdf.output())


def build_txt_report(data):
    """Return the report formatted as a clean UTF-8 plain text string.

    Includes score, score breakdown, detected skills, recommendations,
    and job description matching (if provided), with resilient handling
    for empty or missing sections.
    """
    lines = []
    divider_double = "=" * 72
    divider_single = "-" * 72

    report_date = date.today().strftime("%d %B %Y")

    # Title & Metadata
    lines.append(divider_double)
    lines.append("                         RESUME ANALYSIS REPORT")
    lines.append(divider_double)
    lines.append(f"Generated on: {report_date}")
    lines.append("")

    # Overall Resume Score
    lines.append(divider_single)
    lines.append("OVERALL RESUME SCORE")
    lines.append(divider_single)
    score = data.get("score", 0)
    lines.append(f"Score: {score} / 100")
    lines.append("")

    label, limits = _report_profile(data)
    if label:
        lines.append(label)
    breakdown = data.get("breakdown") or {}
    if breakdown:
        lines.append("Score Breakdown:")
        for name, marks in breakdown.items():
            top = limits.get(name, 10)
            lines.append(f"  - {name}: {marks} / {top}")
    else:
        lines.append("Score Breakdown: (No breakdown details available)")
    lines.extend(_criteria(data))
    lines.append("")

    # Skills Detected
    lines.append(divider_single)
    lines.append("SKILLS DETECTED")
    lines.append(divider_single)
    skills = data.get("skills") or []
    if skills:
        lines.append(f"Total Detected: {len(skills)}")
        lines.append(f"Skills: {', '.join(skills)}")
    else:
        lines.append("No matching skills detected.")
    lines.append("")

    # Recommendations & Suggestions
    lines.append(divider_single)
    lines.append("RECOMMENDATIONS & SUGGESTIONS")
    lines.append(divider_single)

    suggestions = data.get("suggestions") or []
    recommendations = data.get("recommendations") or []

    has_any_advice = False

    if suggestions:
        has_any_advice = True
        lines.append("General Suggestions:")
        for tip in suggestions:
            lines.append(f"  * {tip}")
        lines.append("")

    if recommendations:
        has_any_advice = True
        lines.append("Section-wise Improvement Recommendations:")
        for block in recommendations:
            section_title = block.get("section", "Section")
            tips = block.get("tips", [])
            if tips:
                lines.append(f"  [{section_title}]")
                for item in tips:
                    if isinstance(item, dict):
                        tip_text = item.get("tip", "")
                        example_text = item.get("example", "")
                        if tip_text:
                            lines.append(f"    - {tip_text}")
                        if example_text:
                            lines.append(f"      Example: {example_text}")
                    elif isinstance(item, str):
                        lines.append(f"    - {item}")
        lines.append("")

    if not has_any_advice:
        lines.append("No recommendations needed - your resume appears well-structured!")
        lines.append("")

    # Job Description Match
    match = data.get("job_match") or {}
    if match.get("has_job_description"):
        lines.append(divider_single)
        lines.append("JOB DESCRIPTION MATCH")
        lines.append(divider_single)
        lines.append(f"Match Score: {match.get('match_percentage', 0)}%")
        lines.append(f"Required Skills Found: {match.get('total_matching', 0)} of {match.get('total_required', 0)}")
        matching_skills = match.get("matching_skills") or []
        missing_skills = match.get("missing_skills") or []
        lines.append(f"Matching Skills: {', '.join(matching_skills) if matching_skills else 'None'}")
        lines.append(f"Missing Skills: {', '.join(missing_skills) if missing_skills else 'None'}")
        if match.get("semantic_match_percentage") is not None:
            lines.append(f"Semantic Alignment: {match.get('semantic_match_percentage')}%")
        lines.append("")

    impact = data.get("impact_analysis") or {}
    if impact.get("total_bullets"):
        lines.append(divider_single)
        lines.append("QUANTIFIABLE IMPACT & ACHIEVEMENT ANALYSIS")
        lines.append(divider_single)
        lines.append(
            f"Impact Score: {impact.get('overall_impact_score', 0)}/100 | "
            f"Impact Density: {impact.get('impact_density_ratio', 0)}% "
            f"({impact.get('quantified_bullets', 0)}/{impact.get('total_bullets', 0)} bullets)"
        )
        tiers = impact.get("tier_counts") or {}
        lines.append(
            f"Strong XYZ/STAR: {tiers.get('Strong XYZ / STAR', 0)} | "
            f"Partial: {tiers.get('Partial / Semi-Quantified', 0)} | "
            f"Passive: {tiers.get('Passive / Duty-Based', 0)}"
        )
        for tip in (impact.get("rewrite_suggestions") or [])[:3]:
            lines.append(f"  * {tip}")
        lines.append("")

    seniority = data.get("seniority_analysis") or {}
    if seniority.get("entries_count"):
        lines.append(divider_single)
        lines.append("CAREER SENIORITY & EXPERIENCE SUMMARY")
        lines.append(divider_single)
        lines.append(
            f"Seniority Tier: {seniority.get('seniority_tier', 'N/A')} | "
            f"Net Experience: {seniority.get('net_formatted', '0 mos')}"
        )
        lines.append(
            f"Full-Time: {seniority.get('full_time_formatted', '0 mos')} | "
            f"Internships: {seniority.get('internship_formatted', '0 mos')} | "
            f"Career Velocity: {seniority.get('career_velocity_score', 0)}/100"
        )
        for gap in seniority.get("employment_gaps") or []:
            lines.append(f"  * {gap.get('advisory', '')}")
        lines.append("")

    ats_sim = data.get("ats_simulation") or {}
    if ats_sim and "fidelity_score" in ats_sim:
        lines.append(divider_single)
        lines.append("ATS PARSER FIDELITY SIMULATION")
        lines.append(divider_single)
        lines.append(
            f"Fidelity Score: {ats_sim.get('fidelity_score', 0)}/100 "
            f"({ats_sim.get('fidelity_rating', 'N/A')}) | "
            f"Mode: {ats_sim.get('source_mode', 'text_fallback')}"
        )
        glyphs = ats_sim.get("glyph_audit") or {}
        lines.append(
            f"Column Interleaving: {'Detected' if (ats_sim.get('column_interleaving') or {}).get('detected') else 'None'} | "
            f"Header/Footer Traps: {len((ats_sim.get('header_footer_traps') or {}).get('trapped_contacts', []))} | "
            f"Glyph/Ligature Issues: {glyphs.get('total_issues', 0)}"
        )
        for rec in (ats_sim.get("recommendations") or [])[:4]:
            lines.append(f"  * {rec}")
        lines.append("")

    # Footer
    lines.append(divider_double)
    lines.append("Generated by AI Resume Analyzer")
    lines.append("Scores and suggestions are based on the extracted resume text.")
    lines.append(divider_double)

    return "\n".join(lines)


def build_comparison_txt_report(comparison: dict) -> str:
    """Build a plain-text Resume Optimization Progress Report."""
    lines = [
        "=" * 60,
        "RESUME OPTIMIZATION PROGRESS REPORT",
        "=" * 60,
        f"Score Before: {comparison.get('score_before', 0)} / 100",
        f"Score After : {comparison.get('score_after', 0)} / 100",
        f"Overall Delta: {comparison.get('overall_delta', 0):+d} pts",
        "",
        "CATEGORY DELTAS:",
    ]
    for cat, vals in (comparison.get("category_deltas") or {}).items():
        lines.append(f"  - {cat}: {vals.get('before', 0)} -> {vals.get('after', 0)} ({vals.get('delta', 0):+d})")
    lines.append("")
    lines.append(f"Added Skills  : {', '.join(comparison.get('added_skills') or []) or 'None'}")
    lines.append(f"Dropped Skills: {', '.join(comparison.get('dropped_skills') or []) or 'None'}")
    lines.append(f"Roadmap Tasks Resolved: {(comparison.get('roadmap_resolution') or {}).get('resolved_count', 0)}")
    bdiff = comparison.get("bullet_diff") or {}
    lines.append(f"Lines Added: {bdiff.get('added_count', 0)} | Lines Removed: {bdiff.get('removed_count', 0)}")
    return "\n".join(lines)


def build_comparison_report(comparison: dict) -> bytes:
    """Build a PDF Resume Optimization Progress Report."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_fill_color(*PURPLE)
    pdf.rect(0, 0, pdf.w, 28, "F")
    pdf.set_xy(pdf.l_margin, 8)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Resume Optimization Progress Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(34)
    pdf.set_text_color(*TEXT)

    _heading(pdf, "Score Comparison")
    _write(
        pdf,
        f"Before: {comparison.get('score_before', 0)}/100  ->  "
        f"After: {comparison.get('score_after', 0)}/100  "
        f"({comparison.get('overall_delta', 0):+d} pts)"
    )
    for cat, vals in (comparison.get("category_deltas") or {}).items():
        _write(pdf, f"  {cat}: {vals.get('before', 0)} -> {vals.get('after', 0)} ({vals.get('delta', 0):+d})")

    _heading(pdf, "Skill Differential")
    _write(pdf, "Added Skills: " + (", ".join(comparison.get("added_skills") or []) or "None"))
    _write(pdf, "Dropped Skills: " + (", ".join(comparison.get("dropped_skills") or []) or "None"))

    _heading(pdf, "Roadmap & Bullet Diff")
    _write(pdf, f"Roadmap Tasks Resolved: {(comparison.get('roadmap_resolution') or {}).get('resolved_count', 0)}")
    bdiff = comparison.get("bullet_diff") or {}
    _write(pdf, f"Added Lines: {bdiff.get('added_count', 0)} | Removed Lines: {bdiff.get('removed_count', 0)}")
    return bytes(pdf.output())
