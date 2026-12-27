"""Coordinate resume analysis independently of Flask and session storage."""

from analyzer.action_verb_analyzer import analyze_action_verbs
from analyzer.analysis_context import AnalysisContext
from analyzer.analyzer_runner import AnalyzerRunner
from analyzer.anonymizer import anonymize_resume
from analyzer.ats_checker import analyze_ats
from analyzer.ats_compliance_auditor import audit_ats_compliance
from analyzer.batch_matcher import compare_resume_to_roles
from analyzer.credentials_detector import detect_achievements, detect_certifications
from analyzer.duplicate_detector import detect_duplicates
from analyzer.impact_analyzer import analyze_quantifiable_impact
from analyzer.interview_generator import generate_interview_questions
from analyzer.clarity_auditor import audit_resume_clarity
from analyzer.portfolio_validator import validate_portfolio
from analyzer.learning_planner import build_learning_plan
from analyzer.job_matcher import match_resume_to_job
from analyzer.keyword_analyzer import analyze_keywords
from analyzer.multilingual import normalize_multilingual_resume
from analyzer.project_checker import check_project_descriptions
from analyzer.readability_analyzer import analyze_readability
from analyzer.skill_proficiency import estimate_skill_proficiency
from analyzer.integrity_verifier import verify_resume_integrity
from analyzer.scoring_profiles import score_with_profile
from analyzer.resume_scorer import calculate_resume_score
from analyzer.roadmap_generator import generate_roadmap
from analyzer.section_detector import extract_sections, section_evidence_references
from analyzer.section_quality import analyze_section_quality
from analyzer.seniority_analyzer import analyze_career_seniority
from analyzer.skill_gap_analyzer import analyze_skill_gap
from analyzer.skills_extractor import extract_skills, get_suggestions
from analyzer.suggestions import generate_recommendations
from analyzer.timeline_checker import check_timeline_consistency


def analyze_resume(
    document, filepath, *, job_description="", target_role=None, target_roles=(), runner=None,
    profile_key="auto", plan_weeks=None,
):
    runner = runner or AnalyzerRunner()
    run = runner.run
    resume_text = document.text
    extracted_links = document.links
    section_evidence = run("section_evidence", section_evidence_references, document.structured)
    base_skills = run("skills", extract_skills, resume_text)
    multilingual_analysis = run(
        "multilingual",
        normalize_multilingual_resume,
        resume_text,
        base_skills=base_skills or [],
    )
    language = multilingual_analysis or {}
    is_multilingual = language.get("language", {}).get("is_multilingual", False)
    analysis_text = language.get("normalized_text") or resume_text
    found_skills = None
    if base_skills is not None:
        found_skills = list(dict.fromkeys([*base_skills, *language.get("skills", [])]))

    resume_sections = run("resume_sections", extract_sections, resume_text)
    score_data = run(
        "score",
        calculate_resume_score,
        analysis_text,
        extracted_links=extracted_links,
        found_skills=found_skills,
        resume_sections=resume_sections if resume_sections is not None else {},
    )

    context = AnalysisContext(
        original_text=resume_text,
        normalized_text=analysis_text,
        sections=resume_sections,
        links=extracted_links,
        skills=found_skills,
        job_description=job_description,
        target_role=target_role,
        score_data=score_data,
        runner=runner,
        section_evidence=section_evidence,
    )
    context.results["multilingual"] = multilingual_analysis
    context.results["calibration"] = run(
        "calibration", score_with_profile, resume_text, profile_key=profile_key,
        job_description=job_description, found_skills=found_skills, baseline=score_data,
    )
    context.results["portfolio_audit"] = run(
        "portfolio_audit", validate_portfolio, resume_text, check_reachability=False,
    )
    context.results["clarity_audit"] = run("clarity_audit", audit_resume_clarity, resume_text)
    context.results["integrity_audit"] = run(
        "integrity_audit", verify_resume_integrity, resume_text, resume_sections=resume_sections,
        found_skills=found_skills, requires=("skills", "resume_sections"),
    )
    context.results["skill_proficiency"] = run(
        "skill_proficiency", estimate_skill_proficiency, resume_text, resume_sections=resume_sections,
        found_skills=found_skills, requires=("skills", "resume_sections"),
    )

    _analyze_content(context, filepath)
    _analyze_roles(context, target_roles, is_multilingual)
    job_match = context.results["job_match"]
    context.results["learning_plan"] = None
    if job_match and job_match.get("has_job_description"):
        context.results["learning_plan"] = run(
            "learning_plan", build_learning_plan, job_match.get("missing_skills", []),
            job_description=job_description, weeks=plan_weeks, requires=("job_match",),
        )
    context.anonymized = run(
        "anonymized",
        anonymize_resume,
        resume_text,
        resume_sections,
        raw_skills=base_skills,
        requires=("skills", "resume_sections"),
    )
    return context


def _analyze_content(context, filepath):
    run = context.runner.run
    results = context.results
    results["suggestions"] = run(
        "suggestions", get_suggestions, context.skills, requires=("skills",)
    )

    def section_analysis(name, function):
        return run(
            name,
            function,
            context.original_text,
            resume_sections=context.sections,
            requires=("resume_sections",),
        )

    results["certifications"] = section_analysis("certifications", detect_certifications)
    results["achievements"] = section_analysis("achievements", detect_achievements)
    results["recommendations"] = run(
        "recommendations",
        generate_recommendations,
        context.normalized_text,
        extracted_links=context.links,
    )
    context.keyword_analysis = run(
        "keyword_analysis",
        analyze_keywords,
        context.normalized_text,
        context.job_description,
        resume_sections=context.sections,
        requires=("resume_sections",),
    )
    context.ats_result = run(
        "ats_result",
        analyze_ats,
        context.normalized_text,
        context.skills,
        extracted_links=context.links,
        requires=("skills",),
    )
    results["section_quality"] = section_analysis("section_quality", analyze_section_quality)
    results["project_analysis"] = section_analysis("project_analysis", check_project_descriptions)
    results["action_verbs"] = section_analysis("action_verbs", analyze_action_verbs)
    results["readability"] = run("readability", analyze_readability, context.original_text)
    results["timeline"] = section_analysis("timeline", check_timeline_consistency)
    sections = context.sections or {}
    results["impact_analysis"] = run(
        "impact_analysis",
        analyze_quantifiable_impact,
        requires=("resume_sections",),
        experience_text=sections.get("experience", ""),
        projects_text=sections.get("projects", ""),
    )
    results["ats_audit"] = run(
        "ats_audit",
        audit_ats_compliance,
        filepath=filepath,
        resume_text=context.original_text,
        resume_sections=context.sections,
        requires=("resume_sections",),
    )


def _analyze_roles(context, target_roles, is_multilingual):
    run = context.runner.run
    results = context.results
    sections = context.sections or {}
    skill_inputs = ("skills", "resume_sections")
    results["job_match"] = run(
        "job_match",
        match_resume_to_job,
        context.skills,
        context.job_description,
        requires=skill_inputs,
        resume_text=context.normalized_text,
        resume_sections=context.sections,
        is_multilingual=is_multilingual,
    )
    if results["job_match"] and results["job_match"].get("semantic_status") == "error":
        context.runner.unavailable("semantic_matching")

    if target_roles:
        context.multi_role_match = run(
            "multi_role_match",
            compare_resume_to_roles,
            context.skills,
            target_roles,
            requires=skill_inputs,
            resume_text=context.normalized_text,
            resume_sections=context.sections,
        )
    results["interview_prep"] = run(
        "interview_prep",
        generate_interview_questions,
        requires=(*skill_inputs, "job_match"),
        resume_text=context.original_text,
        found_skills=context.skills,
        resume_sections=context.sections,
        job_match=results["job_match"],
        job_description=context.job_description,
    )
    results["duplicate_analysis"] = run(
        "duplicate_analysis", detect_duplicates, context.original_text
    )
    results["skill_gap"] = run(
        "skill_gap",
        analyze_skill_gap,
        context.skills,
        requires=skill_inputs,
        target_role=context.target_role,
        experience_text=sections.get("experience", ""),
    )
    results["seniority_analysis"] = run(
        "seniority_analysis",
        analyze_career_seniority,
        sections.get("experience", ""),
        target_role=(results["skill_gap"] or {}).get("target_role"),
        requires=("skill_gap",),
    )
    results["roadmap"] = run(
        "roadmap",
        generate_roadmap,
        resume_score=context.score_data["score"],
        score_breakdown=context.score_data["breakdown"],
        found_skills=context.skills,
        ats_result=context.ats_result,
        keyword_analysis=context.keyword_analysis,
        job_match=results["job_match"],
        skill_gap=results["skill_gap"],
        recommendations=results["recommendations"],
        target_role=context.target_role,
    )
