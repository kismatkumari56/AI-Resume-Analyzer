"""Builds downloadable analysis reports (PDF and TXT)."""

from datetime import datetime, timezone
from io import BytesIO
from xml.sax.saxutils import escape

from fpdf import FPDF
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, SimpleDocTemplate

PURPLE = (112, 84, 217)
TEXT = (40, 40, 60)

# Highest mark for each score part (same numbers as score_limits in result.html)
MAX_MARKS = {
    "Contact Information": 10,
    "Professional Summary": 10,
    "Technical Skills": 20,
    "Education": 15,
    "Experience": 15,
    "Projects": 20,
    "Readability": 10,
}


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


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _items(value):
    return value if isinstance(value, (list, tuple)) else []


def _text(value):
    if isinstance(value, str):
        return value.strip()
    if type(value) in (int, float):
        return str(value)
    return ""


def _join(values):
    return ", ".join(filter(None, map(_text, _items(values))))


_LABELS = {
    "net_formatted": "Net experience",
    "full_time_formatted": "Full-time",
    "internship_formatted": "Internships",
    "career_velocity_score": "Career velocity",
    "overall_impact_score": "Impact score",
    "impact_density_ratio": "Impact density",
    "avg_sentence_length": "Average sentence length",
    "sentence_1": "First passage",
    "sentence_2": "Second passage",
    "Strong XYZ / STAR": "Strong XYZ/STAR",
}

_PERCENTAGES = {
    "match_percentage",
    "similarity_percentage",
    "impact_density_ratio",
    "action_verb_diversity",
}


_LIST_FIELDS = {
    "matching_skills",
    "required_skills", "preferred_skills", "optional_skills", "unclear_skills",
    "missing_skills",
    "sections_found",
    "technologies",
    "suggested_alternatives",
    "detected_formats",
    "discussion_points",
}


def _fields(record, *keys):
    parts = []
    for key in keys:
        value = record.get(key)
        text = _text(value)
        if key in _LIST_FIELDS and not text:
            text = _join(value)
        if text:
            label = _LABELS.get(key, key.replace("_", " ").capitalize())
            if key in _PERCENTAGES and not text.endswith("%"):
                text += "%"
            parts.append(f"{label}: {text}")
    return " | ".join(parts)


def _entries(values, *keys):
    for item in _items(values):
        if isinstance(item, dict) and keys == ("message",):
            line = _text(item.get("message"))
        else:
            line = _fields(item, *keys) if isinstance(item, dict) else _text(item)
        if line:
            yield "- " + line


def _advice(data):
    yield from _entries(data.get("suggestions"), "tip", "suggestion", "message")
    for block in _items(data.get("recommendations")):
        if isinstance(block, str):
            yield _text(block)
            continue
        section = _mapping(block)
        tips = list(_entries(section.get("tips"), "tip", "example"))
        if tips:
            name = _text(section.get("section"))
            if name:
                yield f"[{name}]"
            yield from tips
    if data.get("suggestions", []) == [] and data.get("recommendations", []) == []:
        yield "No recommendations needed - your resume appears well-structured!"


def _quality(result):
    summary = _mapping(result.get("summary"))
    yield _fields(summary, "overall_quality", "complete_sections_count", "incomplete_sections_count")
    yield from _entries(summary.get("key_takeaways"), "message")
    sections = result.get("sections")
    records = sections.items() if isinstance(sections, dict) else enumerate(_items(sections))
    for key, record in records:
        if not isinstance(record, dict):
            continue
        name = _text(record.get("name")) or (key.title() if isinstance(key, str) else "")
        line = _fields(record, "status", "quality_score")
        if name or line:
            yield " | ".join(filter(None, [name, line]))
        for field in ("strengths", "gaps", "suggestions"):
            yield from _entries(record.get(field), "message", "suggestion")


def _projects(result):
    yield _fields(result, "overall_status", "quality_score", "total_projects")
    for project in _items(result.get("projects")):
        project = _mapping(project)
        yield _fields(project, "title", "quality_status", "score", "technologies")
        yield from _entries(project.get("missing_details"), "message")
        yield from _entries(project.get("wording_suggestions"), "focus", "suggestion")
    yield from _entries(result.get("general_suggestions"), "message", "suggestion")


def _roadmap(result):
    yield _text(result.get("summary"))
    yield _fields(result, "target_role", "completed_tasks", "total_tasks")
    phases = [p for p in _items(result.get("phases")) if isinstance(p, dict)]
    if not any(_items(p.get("tasks")) for p in phases):
        phases = [{"tasks": result.get("all_tasks")}]
    for phase in phases:
        yield _fields(phase, "name", "timeline")
        for task in _items(phase.get("tasks")):
            if isinstance(task, str):
                yield _text(task)
                continue
            task = _mapping(task)
            line = _fields(task, "title", "description", "priority", "estimated_time")
            if line:
                yield ("[Done] " if task.get("completed") is True else "- ") + line


# Each entry selects a payload key, title, summary fields and nested list fields.
# Restrict exports to findings. Raw text, analyzer internals and IDs stay out.
_FINDINGS = (
    (
        "ats_result",
        "ATS Compatibility",
        ("score", "rating", "sections_found"),
        {
            "missing_sections": ("name",),
            "formatting_issues": ("severity", "message"),
            "recommendations": ("message", "suggestion"),
        },
    ),
    (
        "ats_audit",
        "ATS Structural Compliance",
        ("overall_score", "compliance_rating", "layout_type"),
        {
            "problematic_elements": ("element", "severity", "issue", "recommendation"),
            "recommendations": ("message",),
        },
    ),
    (
        "keyword_analysis",
        "Keyword Analysis",
        ("total_words", "overused_total", "repeated_total"),
        {
            "keywords": ("keyword", "count", "status"),
            "tips": ("tip",),
        },
    ),
    (
        "action_verbs",
        "Action Verb Analysis",
        ("total_action_verbs", "unique_action_verbs", "action_verb_diversity"),
        {
            "repeated_verbs": ("verb", "count", "suggested_alternatives"),
            "sentence_suggestions": ("message", "suggested_alternatives"),
            "recommendations": ("message",),
        },
    ),
    (
        "readability",
        "Readability",
        ("reading_level", "flesch_score", "avg_sentence_length", "long_sentence_count"),
        {
            "recommendations": ("message",),
        },
    ),
    (
        "timeline",
        "Timeline Consistency",
        ("timeline_status", "total_ranges_detected", "detected_formats"),
        {
            "inconsistencies": ("title", "message"),
            "recommendations": ("message",),
        },
    ),
    (
        "duplicate_analysis",
        "Duplicate Content",
        ("summary", "total_duplicates_count"),
        {
            "duplicate_pairs": ("sentence_1", "sentence_2", "similarity_percentage", "suggestion"),
        },
    ),
    (
        "skill_gap",
        "Skill Gap Analysis",
        ("target_role", "match_percentage", "readiness_level", "summary"),
        {
            "matching_skills": ("skill",),
            "missing_skills": ("skill", "priority"),
            "learning_recommendations": ("skill", "learning_tip"),
        },
    ),
    (
        "interview_prep",
        "Interview Preparation",
        ("candidate_level",),
        {
            "questions": ("question", "discussion_points"),
        },
    ),
)


def _sections(data):
    score = _text(data.get("score", 0))
    lines = [f"Score: {score} / 100" if score else "Score unavailable."]
    for name, marks in _mapping(data.get("breakdown")).items():
        if isinstance(name, str) and _text(marks):
            lines.append(f"{name}: {_text(marks)} / {MAX_MARKS.get(name, 10)}")
    if len(lines) == 1:
        lines.append("(No breakdown details available)")
    yield "Overall Resume Score", lines
    yield "Unavailable Sections", _entries(data.get("warnings"), "message")
    skills = data.get("skills", [])
    if isinstance(skills, (list, tuple)):
        yield "Skills Detected", [_join(skills) or "No matching skills detected."]
    yield "Recommendations & Suggestions", _advice(data)

    match = _mapping(data.get("job_match"))
    if match.get("has_job_description") is True:
        percent = _text(match.get("match_percentage"))
        coverage = _text(match.get("required_skill_coverage"))
        yield (
            "Job Description Match",
            [
                f"Match Score: {percent}% match" if percent else "",
                ("Required skill coverage: " + (coverage + "%" if coverage else "Unavailable")
                 if "required_skill_coverage" in match else _fields(match, "total_matching", "total_required")),
                _fields(match, "required_skills", "preferred_skills", "optional_skills", "unclear_skills"),
                _fields(match, "matching_skills", "missing_skills"),
                *_entries(
                    match.get("semantically_related_skills"),
                    "required_skill",
                    "matched_skill",
                    "similarity",
                ),
            ],
        )

    multilingual = _mapping(data.get("multilingual"))
    language = _text(_mapping(multilingual.get("language")).get("name"))
    if language:
        yield "Resume Language", [language]

    for key, title, fields, lists in _FINDINGS:
        result = _mapping(data.get(key))
        lines = [_fields(result, *fields)]
        for field, keys in lists.items():
            entries = list(_entries(result.get(field), *keys))
            if entries:
                lines.append(field.replace("_", " ").capitalize() + ":")
                lines.extend(entries)
        if key == "keyword_analysis":
            match = _mapping(result.get("job_match"))
            for field in ("matched", "missing"):
                keywords = [
                    _text(x.get("keyword")) if isinstance(x, dict) else _text(x)
                    for x in _items(match.get(field))
                ]
                if _join(keywords):
                    lines.append(f"{field.capitalize()} keywords: {_join(keywords)}")
        yield title, lines

    yield "Section Quality", _quality(_mapping(data.get("section_quality")))
    yield "Project Analysis", _projects(_mapping(data.get("project_analysis")))
    yield "Certifications", _entries(data.get("certifications"), "name", "issuer", "year")
    yield "Achievements", _entries(data.get("achievements"), "title", "description")

    impact = _mapping(data.get("impact_analysis"))
    if _text(impact.get("total_bullets")) and impact.get("total_bullets"):
        tiers = _mapping(impact.get("tier_counts"))
        yield (
            "Quantifiable Impact & Achievement Analysis",
            [
                _fields(
                    impact,
                    "overall_impact_score",
                    "impact_density_ratio",
                    "quantified_bullets",
                    "total_bullets",
                ),
                _fields(tiers, "Strong XYZ / STAR", "Partial / Semi-Quantified", "Passive / Duty-Based"),
                *_entries(impact.get("rewrite_suggestions"), "suggestion", "example"),
            ],
        )
    seniority = _mapping(data.get("seniority_analysis"))
    if _text(seniority.get("entries_count")) and seniority.get("entries_count"):
        yield (
            "Career Seniority & Experience Summary",
            [
                _fields(
                    seniority,
                    "seniority_tier",
                    "net_formatted",
                    "full_time_formatted",
                    "internship_formatted",
                    "career_velocity_score",
                ),
                f"Promotions detected: {len(_items(seniority.get('promotions')))}",
                *_entries(seniority.get("employment_gaps"), "advisory"),
            ],
        )
    yield "Resume Improvement Roadmap", _roadmap(_mapping(data.get("roadmap")))


def _report_sections(data):
    for title, entries in _sections(_mapping(data)):
        lines = [line for line in entries if line]
        if lines:
            yield title, lines


def build_txt_report(data):
    lines = [
        "RESUME ANALYSIS REPORT",
        "Generated on " + datetime.now(timezone.utc).astimezone().strftime("%d %B %Y"),
    ]
    for title, entries in _report_sections(data):
        lines.extend(["", title.upper(), "-" * len(title), *entries])
    lines.extend(
        [
            "",
            "Generated by AI Resume Analyzer",
            "Scores and suggestions are based on the extracted resume text.",
        ]
    )
    return "\n".join(lines)


def build_report(data):
    """Render the same findings as TXT with automatic line and page breaks."""
    output = BytesIO()
    doc = SimpleDocTemplate(
        output,
        pagesize=A4,
        title="Resume Analysis Report",
        leftMargin=44,
        rightMargin=44,
        topMargin=42,
        bottomMargin=48,
    )
    heading = ParagraphStyle(
        "heading",
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=HexColor("#5037A3"),
        spaceBefore=12,
        spaceAfter=5,
        keepWithNext=True,
    )
    body = ParagraphStyle(
        "body",
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=HexColor("#28283C"),
        spaceAfter=4,
        splitLongWords=True,
    )
    title = ParagraphStyle("title", parent=heading, fontSize=22, leading=27)
    story = [
        Paragraph("Resume Analysis Report", title),
        Paragraph("Generated on " + datetime.now(timezone.utc).astimezone().strftime("%d %B %Y"), body),
    ]
    for name, lines in _report_sections(data):
        story.append(Paragraph(escape(name), heading))
        for line in lines:
            story.append(Paragraph(escape(line), body))

    def footer(canvas, document):
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(HexColor("#5037A3"))
        canvas.drawString(50, 26, "AI Resume Analyzer")
        canvas.drawRightString(A4[0] - 50, 26, f"Page {document.page}")

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()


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
        lines.append(
            f"  - {cat}: {vals.get('before', 0)} -> {vals.get('after', 0)} ({vals.get('delta', 0):+d})"
        )
    lines.append("")
    lines.append(f"Added Skills  : {', '.join(comparison.get('added_skills') or []) or 'None'}")
    lines.append(f"Dropped Skills: {', '.join(comparison.get('dropped_skills') or []) or 'None'}")
    lines.append(
        f"Roadmap Tasks Resolved: {(comparison.get('roadmap_resolution') or {}).get('resolved_count', 0)}"
    )
    bdiff = comparison.get("bullet_diff") or {}
    lines.append(
        f"Lines Added: {bdiff.get('added_count', 0)} | Lines Removed: {bdiff.get('removed_count', 0)}"
    )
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
        f"({comparison.get('overall_delta', 0):+d} pts)",
    )
    for cat, vals in (comparison.get("category_deltas") or {}).items():
        _write(
            pdf, f"  {cat}: {vals.get('before', 0)} -> {vals.get('after', 0)} ({vals.get('delta', 0):+d})"
        )

    _heading(pdf, "Skill Differential")
    _write(pdf, "Added Skills: " + (", ".join(comparison.get("added_skills") or []) or "None"))
    _write(pdf, "Dropped Skills: " + (", ".join(comparison.get("dropped_skills") or []) or "None"))

    _heading(pdf, "Roadmap & Bullet Diff")
    _write(
        pdf,
        f"Roadmap Tasks Resolved: {(comparison.get('roadmap_resolution') or {}).get('resolved_count', 0)}",
    )
    bdiff = comparison.get("bullet_diff") or {}
    _write(
        pdf, f"Added Lines: {bdiff.get('added_count', 0)} | Removed Lines: {bdiff.get('removed_count', 0)}"
    )
    return bytes(pdf.output())
