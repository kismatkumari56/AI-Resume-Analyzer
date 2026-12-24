"""Shared, request-scoped resume analysis pipeline (Issue #125).

Coordinates text/link extraction, section detection, skill extraction,
scoring, recommendations, and all downstream analyzers through a single
centralized entry point backed by a fresh ``AnalysisContext`` per request.
"""

import inspect
import re
from typing import Any, Callable, Dict, Mapping, Optional

from analyzer.action_verb_analyzer import analyze_action_verbs
from analyzer.ats_checker import analyze_ats
from analyzer.context import AnalysisContext
from analyzer.credentials_detector import detect_achievements, detect_certifications
from analyzer.duplicate_detector import detect_duplicates
from analyzer.job_matcher import match_resume_to_job
from analyzer.keyword_analyzer import analyze_keywords
from analyzer.project_checker import check_project_descriptions
from analyzer.readability_analyzer import analyze_readability
from analyzer.resume_scorer import calculate_resume_score
from analyzer.roadmap_generator import generate_roadmap
from analyzer.section_detector import detect_present_headings, extract_sections
from analyzer.section_quality import analyze_section_quality
from analyzer.skill_gap_analyzer import analyze_skill_gap
from analyzer.skills_extractor import extract_skills, get_suggestions
from analyzer.suggestions import generate_recommendations
from analyzer.timeline_checker import check_timeline_consistency

try:
    from analyzer.resume_extractor import extract_resume_text
except ImportError:  # pragma: no cover - optional document deps in minimal envs
    extract_resume_text = None  # type: ignore[assignment]

try:
    from analyzer.link_extractor import empty_link_summary, extract_resume_links
except ImportError:  # pragma: no cover - optional document deps in minimal envs
    extract_resume_links = None  # type: ignore[assignment]

    def empty_link_summary() -> Dict[str, Any]:
        """Return an empty link summary structure when link_extractor is unavailable."""
        return {
            "links": [],
            "emails": [],
            "linkedin_urls": [],
            "github_urls": [],
            "portfolio_urls": [],
            "phone_numbers": [],
            "embedded_only_links": [],
            "has_embedded_only_links": False,
            "rejected_count": 0,
            "total_count": 0,
        }


MAX_JOB_DESCRIPTION_LENGTH = 20000


class EmptyResumeTextError(ValueError):
    """Raised when a resume contains no readable text to analyze."""


def _extract_contact_info(
    resume_text: str,
    extracted_links: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract basic contact presence and values from plain text and embedded links."""
    email_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", resume_text)
    phone_match = re.search(r"(?<!\w)(?:\+?\d[\d\s()-]{8,}\d)(?!\w)", resume_text)
    text_lower = resume_text.lower()

    email = email_match.group(0) if email_match else None
    phone = phone_match.group(0) if phone_match else None

    if not email and extracted_links:
        link_emails = extracted_links.get("emails") or []
        if link_emails:
            email = link_emails[0]

    if not phone and extracted_links:
        link_phones = extracted_links.get("phone_numbers") or []
        if link_phones:
            phone = link_phones[0]

    has_linkedin = "linkedin.com" in text_lower or bool(
        extracted_links and extracted_links.get("linkedin_urls")
    )
    has_github = "github.com" in text_lower or bool(
        extracted_links and extracted_links.get("github_urls")
    )

    return {
        "email": email,
        "phone": phone,
        "has_email": bool(email),
        "has_phone": bool(phone),
        "has_linkedin": has_linkedin,
        "has_github": has_github,
        "has_profile_link": has_linkedin or has_github,
    }


def _call_stage(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke an analyzer stage passing only keyword arguments it accepts."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)

    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_var_kw:
        return fn(*args, **kwargs)

    filtered_kwargs = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **filtered_kwargs)


def run_analysis_pipeline(
    resume_text: Optional[str] = None,
    *,
    filepath: Optional[str] = None,
    extracted_links: Optional[Dict[str, Any]] = None,
    job_description: Optional[str] = "",
    target_role: Optional[str] = None,
    additional_skills: Optional[Any] = None,
    analysis_text: Optional[str] = None,
    is_multilingual: bool = False,
    hooks: Optional[Mapping[str, Callable[..., Any]]] = None,
) -> Dict[str, Any]:
    """Execute the full resume analysis pipeline in a fresh request-scoped context.

    Args:
        resume_text: Pre-extracted plain text of the resume. If ``None``,
            ``filepath`` must be provided so text can be extracted.
        filepath: Optional path to the uploaded PDF or DOCX file (used for text
            extraction when ``resume_text`` is ``None`` and for hyperlink extraction).
        extracted_links: Optional pre-extracted link summary (e.g. from unified
            ``extract_resume_document``) to avoid re-parsing the uploaded file.
        job_description: Optional target job description text.
        target_role: Optional target career role name.
        hooks: Optional mapping of analyzer overrides (primarily for testing).

    Returns:
        Dictionary containing all analysis outputs, the build-ready ``report``
        dictionary, and the request-scoped ``context`` (``AnalysisContext``).
    """
    stage_hooks = hooks or {}

    fn_extract_text = stage_hooks.get("extract_resume_text", extract_resume_text)
    fn_extract_links = stage_hooks.get("extract_resume_links", extract_resume_links)
    fn_extract_sections = stage_hooks.get("extract_sections", extract_sections)
    fn_extract_skills = stage_hooks.get("extract_skills", extract_skills)
    fn_get_suggestions = stage_hooks.get("get_suggestions", get_suggestions)
    fn_detect_certifications = stage_hooks.get("detect_certifications", detect_certifications)
    fn_detect_achievements = stage_hooks.get("detect_achievements", detect_achievements)
    fn_calculate_score = stage_hooks.get("calculate_resume_score", calculate_resume_score)
    fn_generate_recommendations = stage_hooks.get(
        "generate_recommendations", generate_recommendations
    )
    fn_analyze_keywords = stage_hooks.get("analyze_keywords", analyze_keywords)
    fn_analyze_ats = stage_hooks.get("analyze_ats", analyze_ats)
    fn_analyze_section_quality = stage_hooks.get(
        "analyze_section_quality", analyze_section_quality
    )
    fn_check_projects = stage_hooks.get(
        "check_project_descriptions", check_project_descriptions
    )
    fn_analyze_action_verbs = stage_hooks.get(
        "analyze_action_verbs", analyze_action_verbs
    )
    fn_analyze_readability = stage_hooks.get("analyze_readability", analyze_readability)
    fn_check_timeline = stage_hooks.get(
        "check_timeline_consistency", check_timeline_consistency
    )
    fn_match_job = stage_hooks.get("match_resume_to_job", match_resume_to_job)
    fn_detect_duplicates = stage_hooks.get("detect_duplicates", detect_duplicates)
    fn_analyze_skill_gap = stage_hooks.get("analyze_skill_gap", analyze_skill_gap)
    fn_generate_roadmap = stage_hooks.get("generate_roadmap", generate_roadmap)

    normalized_jd = str(job_description or "")[:MAX_JOB_DESCRIPTION_LENGTH]
    normalized_role = str(target_role or "").strip() or None

    # 1. Create an isolated AnalysisContext for this single request
    ctx = AnalysisContext(
        filepath=filepath,
        original_text=resume_text,
        resume_text=resume_text or "",
        job_description=normalized_jd,
        target_role=normalized_role,
    )

    # 2. Extract resume text if not already supplied
    if resume_text is None:
        if not filepath:
            raise ValueError("Either resume_text or filepath must be provided.")
        if fn_extract_text is None:
            raise ImportError("Resume text extractor dependencies are not installed.")
        extracted_text = fn_extract_text(filepath)
        ctx.original_text = extracted_text
        ctx.resume_text = extracted_text or ""

    if not ctx.resume_text.strip():
        raise EmptyResumeTextError("No readable text found in resume.")

    # 3. Extract embedded hyperlinks/contact URIs (optional stage, fails silently)
    if extracted_links is not None:
        ctx.extracted_links = extracted_links
    elif filepath and fn_extract_links is not None:
        try:
            ctx.extracted_links = (
                _call_stage(
                    fn_extract_links,
                    filepath,
                    resume_text=ctx.resume_text,
                    fail_silently=True,
                )
                or empty_link_summary()
            )
        except Exception as exc:
            ctx.stage_errors["extract_resume_links"] = type(exc).__name__
            ctx.extracted_links = empty_link_summary()
    else:
        ctx.extracted_links = empty_link_summary()

    # 4. Extract contact information once
    ctx.contact_info = _extract_contact_info(ctx.resume_text, ctx.extracted_links)

    # 5. Detect canonical resume sections once
    ctx.resume_sections = fn_extract_sections(ctx.resume_text)
    if ctx.resume_sections is None:
        ctx.resume_sections = {}

    if not ctx.resume_sections:
        ctx.present_headings = set()
    else:
        tracked_keys = (
            "summary", "objective", "skills", "education",
            "experience", "internships", "projects", "certifications", "achievements",
        )
        empty_present_keys = [
            k for k in tracked_keys
            if k in ctx.resume_sections and not (ctx.resume_sections.get(k) or "").strip()
        ]
        non_empty_keys = {
            k for k, v in ctx.resume_sections.items() if (v or "").strip()
        }
        if empty_present_keys:
            detected = detect_present_headings(ctx.resume_text)
            ctx.present_headings = non_empty_keys | (detected & set(empty_present_keys))
        else:
            ctx.present_headings = non_empty_keys

    # 6. Extract skills once (merge optional multilingual skills without duplicating scan)
    base_skills = fn_extract_skills(ctx.resume_text) or []
    if additional_skills:
        ctx.skills = list(dict.fromkeys(list(base_skills) + list(additional_skills)))
    else:
        ctx.skills = base_skills

    # 7. Run dependent analyzers, passing precomputed sections, skills, and links
    ctx.certifications = (
        fn_detect_certifications(
            ctx.resume_text,
            resume_sections=ctx.resume_sections,
        )
        or []
    )
    ctx.achievements = (
        fn_detect_achievements(
            ctx.resume_text,
            resume_sections=ctx.resume_sections,
        )
        or []
    )
    ctx.suggestions = fn_get_suggestions(ctx.skills) or []

    score_data = (
        _call_stage(
            fn_calculate_score,
            ctx.resume_text,
            extracted_links=ctx.extracted_links,
            skills=ctx.skills,
            resume_sections=ctx.resume_sections,
        )
        or {}
    )
    ctx.score_data = score_data
    ctx.resume_score = score_data.get("score", 0)
    ctx.score_breakdown = score_data.get("breakdown", {})
    ctx.technical_skills = score_data.get("detected_skills")

    ctx.recommendations = (
        _call_stage(
            fn_generate_recommendations,
            ctx.resume_text,
            extracted_links=ctx.extracted_links,
            resume_sections=ctx.resume_sections,
            found_skills=ctx.skills,
            present_headings=ctx.present_headings,
        )
        or []
    )

    ctx.keyword_analysis = (
        fn_analyze_keywords(
            ctx.resume_text,
            ctx.job_description,
            resume_sections=ctx.resume_sections,
        )
        or {}
    )

    ctx.ats_result = (
        _call_stage(
            fn_analyze_ats,
            ctx.resume_text,
            ctx.skills,
            extracted_links=ctx.extracted_links,
            resume_sections=ctx.resume_sections,
            present_headings=ctx.present_headings,
        )
        or {}
    )

    ctx.section_quality = (
        _call_stage(
            fn_analyze_section_quality,
            ctx.resume_text,
            resume_sections=ctx.resume_sections,
            skills=ctx.skills,
        )
        or {}
    )

    ctx.project_analysis = (
        _call_stage(
            fn_check_projects,
            ctx.resume_text,
            resume_sections=ctx.resume_sections,
            skills=ctx.skills,
        )
        or {}
    )

    ctx.action_verb_analysis = (
        fn_analyze_action_verbs(
            ctx.resume_text,
            resume_sections=ctx.resume_sections,
        )
        or {}
    )

    ctx.readability_analysis = fn_analyze_readability(ctx.resume_text) or {}

    ctx.timeline_analysis = (
        fn_check_timeline(
            ctx.resume_text,
            resume_sections=ctx.resume_sections,
        )
        or {}
    )

    matcher_text = analysis_text if analysis_text is not None else ctx.resume_text
    ctx.job_match = (
        _call_stage(
            fn_match_job,
            ctx.skills,
            ctx.job_description,
            resume_text=matcher_text,
            resume_sections=ctx.resume_sections,
            is_multilingual=is_multilingual,
        )
        or {}
    )

    ctx.duplicate_analysis = fn_detect_duplicates(ctx.resume_text) or {}

    ctx.skill_gap = (
        _call_stage(
            fn_analyze_skill_gap,
            ctx.skills,
            target_role=ctx.target_role,
            experience_text=ctx.resume_sections.get("experience", ""),
        )
        or {}
    )

    ctx.roadmap = (
        fn_generate_roadmap(
            resume_score=ctx.resume_score,
            score_breakdown=ctx.score_breakdown,
            found_skills=ctx.skills,
            ats_result=ctx.ats_result,
            keyword_analysis=ctx.keyword_analysis,
            job_match=ctx.job_match,
            skill_gap=ctx.skill_gap,
            recommendations=ctx.recommendations,
            target_role=ctx.target_role,
        )
        or {}
    )

    ctx.report = {
        "score": ctx.resume_score,
        "breakdown": ctx.score_breakdown,
        "skills": ctx.skills,
        "suggestions": ctx.suggestions,
        "section_quality": ctx.section_quality,
        "project_analysis": ctx.project_analysis,
        "action_verbs": ctx.action_verb_analysis,
        "readability": ctx.readability_analysis,
        "timeline": ctx.timeline_analysis,
        "certifications": ctx.certifications,
        "achievements": ctx.achievements,
        "recommendations": ctx.recommendations,
        "job_match": ctx.job_match,
        "duplicate_analysis": ctx.duplicate_analysis,
        "skill_gap": ctx.skill_gap,
        "roadmap": ctx.roadmap,
    }

    return {
        "context": ctx,
        "resume_text": ctx.resume_text,
        "extracted_links": ctx.extracted_links,
        "contact_info": ctx.contact_info,
        "resume_sections": ctx.resume_sections,
        "skills": ctx.skills,
        "found_skills": ctx.skills,
        "skill_count": len(ctx.skills),
        "suggestions": ctx.suggestions,
        "score_data": ctx.score_data,
        "score": ctx.resume_score,
        "resume_score": ctx.resume_score,
        "score_breakdown": ctx.score_breakdown,
        "category_details": score_data.get("category_details", {}),
        "overall_explanation": score_data.get("overall_explanation", ""),
        "scoring_formula": score_data.get("scoring_formula", ""),
        "improvement_areas": score_data.get("improvement_areas", []),
        "recommendations": ctx.recommendations,
        "keyword_analysis": ctx.keyword_analysis,
        "ats_result": ctx.ats_result,
        "section_quality": ctx.section_quality,
        "project_analysis": ctx.project_analysis,
        "action_verb_analysis": ctx.action_verb_analysis,
        "readability_analysis": ctx.readability_analysis,
        "timeline_analysis": ctx.timeline_analysis,
        "certifications": ctx.certifications,
        "achievements": ctx.achievements,
        "job_match": ctx.job_match,
        "duplicate_analysis": ctx.duplicate_analysis,
        "skill_gap": ctx.skill_gap,
        "target_role": ctx.target_role,
        "roadmap": ctx.roadmap,
        "report": ctx.report,
    }
