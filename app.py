import uuid
import io
from itertools import zip_longest

import json
import os
import secrets
import sqlite3
import threading
import webbrowser

from werkzeug.utils import secure_filename
from docx.opc.exceptions import PackageNotFoundError
from flask import (
    Flask, Request, abort, jsonify, redirect, render_template, request,
    send_file, session, url_for,
)
from analyzer.anonymizer import anonymize_resume, build_blind_screening_pdf

from analyzer.docx_reader import DocxReadError, check_docx_file

from analyzer.resume_extractor import extract_resume_text, extract_resume_document
from analyzer.ocr import OCRError
from analyzer.section_detector import extract_sections, section_evidence_references
from analyzer.skill_context import demonstrated_skills
from analyzer.skills_extractor import extract_skill_context, get_suggestions
from analyzer.resume_scorer import CATEGORY_MAX_SCORES
from analyzer.resume_comparison import analyze_version, compare_versions
from analyzer.suggestions import generate_recommendations
from analyzer.keyword_analyzer import analyze_keywords
from analyzer.ats_checker import analyze_ats
from analyzer.claim_verifier import verify_claims
from analyzer.density_auditor import audit_resume_density
from analyzer.clarity_auditor import audit_resume_clarity
from analyzer.integrity_verifier import verify_resume_integrity
from analyzer.cover_letter_generator import export_cover_letter, generate_cover_letter
from analyzer.embedding_cache import embedding_scope
from analyzer.batch_matcher import build_multi_role_pdf, compare_resume_to_roles
from analyzer.interview_generator import generate_interview_questions
from analyzer.ats_compliance_auditor import audit_ats_compliance
from analyzer.job_matcher import match_resume_to_job
from analyzer.learning_planner import (
    build_learning_plan,
    export_learning_plan_json,
    export_learning_plan_markdown,
)
from analyzer.portfolio_validator import validate_portfolio
from analyzer.skill_proficiency import estimate_skill_proficiency
from analyzer.revision_diff import compare_resume_revisions
from analyzer.report_generator import build_report
from analyzer.scoring_profiles import SCORING_PROFILES, score_with_profile
from analyzer.api_v1 import api_v1, error_response
from analyzer.shortlist_exporter import export_shortlist
from analyzer.resume_integrity import audit_resume_integrity
from analyzer.multilingual import normalize_multilingual_resume
from analyzer.report_generator import (
    build_comparison_report,
    build_comparison_txt_report,
    build_report,
    build_txt_report,
)
from analyzer.version_comparator import build_analysis_snapshot, compare_resume_analyses
from analyzer.section_quality import analyze_section_quality
from analyzer.project_checker import check_project_descriptions
from analyzer.action_verb_analyzer import analyze_action_verbs
from analyzer.readability_analyzer import analyze_readability
from analyzer.timeline_checker import check_timeline_consistency
from analyzer.impact_analyzer import analyze_quantifiable_impact
from analyzer.seniority_analyzer import analyze_career_seniority
from analyzer.credentials_detector import detect_certifications, detect_achievements
from analyzer.validator import (
    ALLOWED_EXTENSIONS,
    MAX_JOB_DESCRIPTION_LENGTH,
    format_error_response,
    validate_report_download,
    validate_resume_upload,
    wants_json_response,
)
from analyzer.duplicate_detector import detect_duplicates
from analyzer.resume_comparator import compare_resumes as compare_resume_versions
from analyzer.skill_gap_analyzer import analyze_skill_gap, get_supported_roles
from analyzer.roadmap_generator import (
    calculate_roadmap_progress,
    generate_roadmap,
)
from analyzer.roadmap_store import RoadmapStore
from analyzer.temp_manager import (
    DEFAULT_TEMP_DIR,
    cleanup_stale_temp_files,
    generate_secure_filename,
    get_temp_upload_dir,
    remove_temp_file,
)


MAX_RESUME_BYTES = 10 * 1024 * 1024


ALLOWED_EXTENSIONS = {".pdf", ".docx"}
# The optional job description is cut to this many characters
MAX_JOB_DESCRIPTION_LENGTH = 20000
class ResumeRequest(Request):
    @property
    def max_content_length(self):
        # Allow both files and the multipart form overhead.
        if self.endpoint == "compare":
            return 2 * MAX_RESUME_BYTES + 1024 * 1024
        return super().max_content_length


app = Flask(__name__)
app.jinja_env.globals.update(scoring_profiles=SCORING_PROFILES, default_limits=CATEGORY_MAX_SCORES)
app.request_class = ResumeRequest
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)

app.config["UPLOAD_FOLDER"] = os.environ.get("RESUME_UPLOAD_FOLDER", DEFAULT_TEMP_DIR)
app.config["MAX_CONTENT_LENGTH"] = MAX_RESUME_BYTES
app.config["ROADMAP_DATABASE"] = os.environ.get(
    "ROADMAP_DATABASE", os.path.join(app.instance_path, "roadmaps.sqlite3")
)

# Ensure dedicated temporary upload directory exists with restricted permissions
get_temp_upload_dir(app.config["UPLOAD_FOLDER"])
cleanup_stale_temp_files(app.config["UPLOAD_FOLDER"])


app.register_blueprint(api_v1)


@app.errorhandler(413)
def handle_request_entity_too_large(error):
    if request.path.startswith("/api/v1/"):
        return error_response(413, "PayloadTooLarge", "Uploaded file or request body exceeds size limit.")
    return error, 413


@app.route("/")
def home():
    return render_template("index.html", supported_roles=get_supported_roles())


@app.route("/analyze", methods=["POST"])
@app.route("/api/analyze", methods=["POST"])
@embedding_scope()
def analyze():

    filepath = None

    is_valid, file, extension, error_resp = validate_resume_upload(request)
    if not is_valid:
        return error_resp

    # Used in messages shown to the user: "PDF" or "DOCX"
    file_type = extension[1:].upper()
    unique_filename = generate_secure_filename(extension)

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        unique_filename
    )

    try:
        file.save(filepath)

        document = extract_resume_document(filepath)
        resume_text = document.text
        extracted_links = document.links
        section_evidence = section_evidence_references(document.structured)

        if not resume_text.strip():
            msg = f"No readable text found in this {file_type}."
            return format_error_response(
                message=msg,
                status_code=422 if wants_json_response(request) else 200,
                error_code="EMPTY_DOCUMENT_TEXT",
                request=request,
                legacy_200_for_html=True,
            )

        multilingual_analysis = normalize_multilingual_resume(resume_text)
        is_multilingual = multilingual_analysis["language"]["is_multilingual"]
        analysis_text = (
            multilingual_analysis["normalized_text"]
            if is_multilingual
            else resume_text
        )

        # Detect and organize sections (supports English & cross-lingual headings)
        resume_sections = extract_sections(resume_text)

        skill_context = extract_skill_context(resume_text)
        found_skills = demonstrated_skills(skill_context)
        # Detect Certifications and Achievements (Issue #56)
        certifications = detect_certifications(
            resume_text,
            resume_sections=resume_sections
        )
        achievements = detect_achievements(
            resume_text,
            resume_sections=resume_sections
        )

        # Generate Suggestions
        suggestions = get_suggestions(found_skills)

        # Job description (optional) and scoring profile selection (Issue #161)
        job_description = request.form.get("job_description", "")
        job_description = job_description[:MAX_JOB_DESCRIPTION_LENGTH]
        selected_profile = request.form.get("scoring_profile", "default").strip().lower()
        if selected_profile != "auto" and selected_profile not in SCORING_PROFILES:
            return format_error_response(
                message="Unknown scoring profile.", status_code=400,
                error_code="INVALID_SCORING_PROFILE", request=request,
            )

        # Calculate Role-Calibrated Resume Score
        calibration = score_with_profile(
            resume_text,
            profile_key=selected_profile,
            job_description=job_description,
            found_skills=found_skills,
            extracted_links=extracted_links,
            skill_context=skill_context,
        )
        score_data = calibration.pop("score_data")
        scoring_profile = score_data["scoring_profile"]
        recommendations = generate_recommendations(resume_text)
        resume_score = score_data["score"] or 0
        score_breakdown = score_data["breakdown"]
        category_details = score_data.get("category_details", {})
        overall_explanation = score_data.get("overall_explanation", "")
        scoring_formula = score_data.get("scoring_formula", "")
        improvement_areas = score_data.get("improvement_areas", [])

        # Section-wise improvement recommendations
        recommendations = generate_recommendations(analysis_text)
        # Keyword analysis (optional job description from the form)
        job_description = request.form.get("job_description", "")
        job_description = job_description[:MAX_JOB_DESCRIPTION_LENGTH]

        keyword_analysis = analyze_keywords(analysis_text, job_description)
        # ATS Compatibility Analysis
        ats_result = analyze_ats(analysis_text, found_skills)
        recommendations = generate_recommendations(resume_text, extracted_links=extracted_links)
        # Keyword analysis (optional job description from the form or JSON payload)
        if request.is_json and request.json:
            job_description = request.json.get("job_description", "")
        else:
            job_description = request.form.get("job_description", "")
        job_description = str(job_description or "")[:MAX_JOB_DESCRIPTION_LENGTH]

        keyword_analysis = analyze_keywords(
            resume_text,
            job_description,
            resume_sections=resume_sections
        )
        # ATS Compatibility Analysis
        ats_result = analyze_ats(resume_text, found_skills, extracted_links=extracted_links)

        # Section Quality Analysis (Issue #51)
        section_quality = analyze_section_quality(
            resume_text,
            resume_sections=resume_sections
        )

        # Project Description Quality Analysis (Issue #52)
        project_analysis = check_project_descriptions(
            resume_text,
            resume_sections=resume_sections
        )

        # Action Verb Analysis (Issue #54)
        action_verb_analysis = analyze_action_verbs(
            resume_text,
            resume_sections=resume_sections
        )

        # Readability Analysis (Issue #55)
        readability_analysis = analyze_readability(resume_text)

        # Timeline & Date Consistency Analysis (Issue #53)
        timeline_analysis = check_timeline_consistency(
            resume_text,
            resume_sections=resume_sections
        )
        # Quantifiable Impact & Achievement Metrics Analysis (Issue #108)
        impact_analysis = analyze_quantifiable_impact(
            experience_text=resume_sections.get("experience", ""),
            projects_text=resume_sections.get("projects", ""),
        )

        # ATS Structural Compliance Audit (Issue #82)
        ats_audit = audit_ats_compliance(
            filepath=filepath,
            resume_text=resume_text,
            resume_sections=resume_sections,
        )

        # Skill Substantiation & Claim Consistency Audit
        integrity_audit = verify_resume_integrity(
            resume_text,
            resume_sections=resume_sections,
            found_skills=found_skills,
        )

        # Offline Skill-to-Evidence Grounding & Portfolio Claim Audit (Issue #134)
        claim_verification = verify_claims(
            found_skills=found_skills,
            resume_sections=resume_sections,
            extracted_links=extracted_links,
            resume_text=resume_text,
        )

        # Temporal Skill Recency & Career Trajectory Estimator
        skill_proficiency = estimate_skill_proficiency(
            resume_text,
            resume_sections=resume_sections,
            found_skills=found_skills,
        )

        # Portfolio & Link Signal Validation (offline-safe defaults)
        portfolio_audit = validate_portfolio(resume_text, check_reachability=False)

        # Tone, Buzzword & Passive Voice Clarity Audit
        clarity_audit = audit_resume_clarity(resume_text)

        # Section-Level Density, Sentence Variety & Jargon Balance Audit
        density_audit = audit_resume_density(resume_text, resume_sections=resume_sections)

        # Job Description Matching
        job_match = match_resume_to_job(
            found_skills,
            job_description,
            resume_text=analysis_text,
            resume_sections=resume_sections,
            is_multilingual=is_multilingual,
        )

        # Multi-Role Portfolio Matching (Issue #86)
        role_titles = request.form.getlist("target_role_titles[]")
        role_jds = request.form.getlist("target_role_jds[]")
        target_roles = [
            {"role_name": title.strip(), "job_description": jd[:MAX_JOB_DESCRIPTION_LENGTH]}
            for title, jd in zip_longest(role_titles, role_jds, fillvalue="")
            if jd and jd.strip()
        ]
        multi_role_match = None
        if target_roles:
            multi_role_match = compare_resume_to_roles(
                found_skills,
                target_roles,
                timeout_seconds=app.config.get("ROLE_COMPARISON_TIMEOUT_SECONDS", 30.0),
                resume_text=resume_text,
                resume_sections=resume_sections,
            )
            if multi_role_match["status"] == "failed":
                message = "All role evaluations were unavailable. Please retry the comparison."
                if wants_json_response(request):
                    return jsonify(status="error", error=message, code="ROLE_COMPARISON_FAILED",
                                   multi_role_match=multi_role_match), 503
                return format_error_response(
                    message=message, status_code=503, error_code="ROLE_COMPARISON_FAILED",
                    request=request, legacy_200_for_html=False,
                )
        # Dynamic Interview Question Generator (Issue #84)
        interview_prep = generate_interview_questions(
            resume_text=resume_text,
            found_skills=found_skills,
            resume_sections=resume_sections,
            job_match=job_match,
            job_description=job_description,
        )
        # Semantic and Exact Duplicate Content Detection
        duplicate_analysis = detect_duplicates(resume_text)
        # Personalized Skill Gap Analysis against selected or best-matching career role
        if request.is_json and request.json:
            raw_role = request.json.get("target_role", "")
        else:
            raw_role = request.form.get("target_role", "")
        target_role = str(raw_role or "").strip() or None
        skill_gap = analyze_skill_gap(
            found_skills,
            target_role=target_role,
            experience_text=resume_sections.get("experience", ""),
        )
        # Career Seniority & Progression Analysis (Issue #109)
        seniority_analysis = analyze_career_seniority(
            resume_sections.get("experience", ""),
            target_role=skill_gap.get("target_role"),
        )
        # Generate personalized 3-phase improvement roadmap from actual analysis results
        roadmap = generate_roadmap(
            scoring_profile=scoring_profile,
            resume_score=resume_score,
            score_breakdown=score_breakdown,
            found_skills=found_skills,
            ats_result=ats_result,
            keyword_analysis=keyword_analysis,
            job_match=job_match,
            skill_gap=skill_gap,
            recommendations=recommendations,
            target_role=target_role,
        )
        migrate_legacy_roadmap()
        roadmap_id = save_new_roadmap(roadmap)
        # Kept on the server: browsers drop cookies over about 4 KB.
        roadmap_store().save_analysis(session["roadmap_owner"], {
            "text": resume_text,
            "scoring_profile": scoring_profile["key"],
            "score": resume_score,
            "breakdown": score_breakdown,
            "skills": found_skills,
            "readability": readability_analysis,
            "word_count": len(resume_text.split()),
        })
        # Older versions stored the resume text in the cookie.
        session.pop("last_analysis_snapshot", None)

        # Evidence-Backed Cover Letter & Talking Points (Issue #143)
        cover_letter = generate_cover_letter(
            resume_text=resume_text,
            found_skills=found_skills,
            resume_sections=resume_sections,
            job_match=job_match,
            job_description=job_description,
        )

        # Multi-Week Milestone Study & Skill-Gap Learning Plan
        raw_weeks = request.form.get("plan_weeks", "").strip()
        plan_weeks = int(raw_weeks) if raw_weeks in ("4", "8") else None
        learning_plan = (
            build_learning_plan(
                job_match.get("missing_skills", []),
                job_description=job_description,
                weeks=plan_weeks,
            )
            if job_match.get("has_job_description")
            else None
        )

        # Results for the PDF report (sent back by the Download button)
        report = {
            "scoring_profile": scoring_profile,
            "category_formulas": score_data["category_formulas"],
            "score": resume_score,
            "breakdown": score_breakdown,
            "skills": found_skills,
            "suggestions": suggestions,
            "calibration": calibration,
            "interview_prep": interview_prep,
            "multilingual": multilingual_analysis,
            "ats_audit": ats_audit,
            "section_quality": section_quality,
            "project_analysis": project_analysis,
            "action_verbs": action_verb_analysis,
            "readability": readability_analysis,
            "timeline": timeline_analysis,
            "impact_analysis": impact_analysis,
            "certifications": certifications,
            "achievements": achievements,
            "recommendations": recommendations,
            "job_match": job_match,
            "density_audit": density_audit,
            "learning_plan": learning_plan,
            "clarity_audit": clarity_audit,
            "portfolio_audit": portfolio_audit,
            "skill_proficiency": skill_proficiency,
            "integrity_audit": integrity_audit,
            "claim_verification": claim_verification,
            "duplicate_analysis": duplicate_analysis,
            "skill_gap": skill_gap,
            "seniority_analysis": seniority_analysis,
            "roadmap": roadmap,
        }
        multi_role_report = {
            "score": resume_score,
            "multi_role_match": multi_role_match,
        }
        anonymized = anonymize_resume(resume_text, resume_sections, found_skills)
        blind_report = {
            "score": resume_score,
            "skills": found_skills,
            "anonymized": anonymized,
        }


        print("\n========== RESUME ANALYSIS ==========")
        print("DETECTED LANGUAGE:", multilingual_analysis["language"]["name"])
        print("DETECTED SKILLS:", found_skills)
        print("SCORING PROFILE:", calibration.get("profile_key"))
        if multi_role_match and multi_role_match.get("has_roles"):
            print("MULTI-ROLE EVALUATED:", multi_role_match.get("total_roles_evaluated"))
        print("INTERVIEW QUESTIONS:", interview_prep.get("total_questions"), interview_prep.get("candidate_level"))
        print("ATS AUDIT SCORE:", ats_audit.get("overall_score"), ats_audit.get("layout_type"))
        print("SECTION QUALITY:", section_quality.get("summary", {}).get("overall_quality"))
        print("PROJECTS STATUS:", project_analysis.get("overall_status"))
        print("ACTION VERBS COUNT:", action_verb_analysis.get("total_action_verbs"))
        print("TIMELINE STATUS:", timeline_analysis.get("timeline_status"))
        print("CERTIFICATIONS:", certifications)
        print("ACHIEVEMENTS:", achievements)
        print("RESUME SCORE:", resume_score)
        print("SCORE BREAKDOWN:", score_breakdown)
        print("READABILITY LEVEL:", readability_analysis.get("reading_level"))
        print("AVG SENTENCE LENGTH:", readability_analysis.get("avg_sentence_length"))
        print("DUPLICATE STATEMENTS DETECTED:", duplicate_analysis.get("total_duplicates_count"))
        print("TARGET ROLE:", skill_gap.get("target_role"))
        print("SKILL GAP MATCH:", f"{skill_gap.get('match_percentage')}% ({skill_gap.get('readiness_level')})")
        print("ROADMAP TASKS:", roadmap.get("total_tasks"))
        if job_match.get("has_job_description"):
            print("JOB MATCH SCORE:", job_match.get("match_percentage"))
            if job_match.get("semantic_match_percentage") is not None:
                print("SEMANTIC SIMILARITY:", job_match.get("semantic_match_percentage"))
        print("=====================================\n")

        # API JSON response for API clients
        if wants_json_response(request):
            return jsonify({
                "status": "success",
                "score": resume_score,
                "score_breakdown": score_breakdown,
                "scoring_profile": scoring_profile,
                "category_details": category_details,
                "skills": found_skills,
                "skill_count": len(found_skills),
                "skill_context": skill_context,
                "suggestions": suggestions,
                "recommendations": recommendations,
                "ats_result": ats_result,
                "job_match": job_match,
                "multi_role_match": multi_role_match,
                "keyword_analysis": keyword_analysis,
                "section_quality": section_quality,
                "project_analysis": project_analysis,
                "action_verbs": action_verb_analysis,
                "readability": readability_analysis,
                "timeline": timeline_analysis,
                "impact_analysis": impact_analysis,
                "certifications": certifications,
                "achievements": achievements,
                "duplicate_analysis": duplicate_analysis,
                "skill_gap": skill_gap,
                "claim_verification": claim_verification,
                "seniority_analysis": seniority_analysis,
                "roadmap": roadmap,
                "roadmap_id": roadmap_id,
                "resume_sections": resume_sections,
                "extracted_links": extracted_links,
                "section_evidence": section_evidence,
                "report": report,
            }), 200

        # Display Results
        return render_template(
            "result.html",
            found_skills=found_skills,
            suggestions=suggestions,
            skill_count=len(found_skills),
            skill_context=skill_context,
            resume_text=resume_text,
            resume_score=resume_score,
            score_breakdown=score_breakdown,
            calibration=calibration,

            category_details=category_details,
            overall_explanation=overall_explanation,
            scoring_formula=scoring_formula,
            improvement_areas=improvement_areas,

            recommendations=recommendations,
            keyword_analysis=keyword_analysis,
            ats_result=ats_result,
            density_audit=density_audit,
            clarity_audit=clarity_audit,
            portfolio_audit=portfolio_audit,
            skill_proficiency=skill_proficiency,
            integrity_audit=integrity_audit,
            claim_verification=claim_verification,
            cover_letter=cover_letter,
            cover_letter_json=json.dumps(cover_letter),
            interview_prep=interview_prep,
            multilingual_analysis=multilingual_analysis,
            ats_audit=ats_audit,
            section_quality=section_quality,
            project_analysis=project_analysis,
            action_verb_analysis=action_verb_analysis,
            readability_analysis=readability_analysis,
            timeline_analysis=timeline_analysis,
            impact_analysis=impact_analysis,
            resume_sections=resume_sections,
            section_evidence=section_evidence,
            certifications=certifications,
            achievements=achievements,
            job_match=job_match,
            learning_plan=learning_plan,
            learning_plan_json=export_learning_plan_json(learning_plan) if learning_plan else "",
            job_description=job_description,
            duplicate_analysis=duplicate_analysis,
            skill_gap=skill_gap,
            seniority_analysis=seniority_analysis,
            supported_roles=get_supported_roles(),
            selected_role=target_role,
            roadmap=roadmap,
            roadmap_id=roadmap_id,
            anonymized=anonymized,
            blind_report_json=json.dumps(blind_report),
            multi_role_match=multi_role_match,
            multi_role_report_json=json.dumps(multi_role_report),
            extracted_links=extracted_links,
            report_json=json.dumps(report)
        )


    except (DocxReadError, PackageNotFoundError) as error:
        # DocxReadError messages are written for the user, so they are safe
        # to show. PackageNotFoundError comes from python-docx when the
        # uploaded file is not a valid DOCX.
        msg = (
            "This file is not a valid DOCX document."
            if isinstance(error, PackageNotFoundError)
            else str(error)
        )
        return format_error_response(
            message=msg,
            status_code=400,
            error_code="INVALID_DOCX_FILE",
            request=request,
            legacy_200_for_html=True,
        )

    except OCRError as error:
        # OCR errors (e.g. missing tesseract or image read failure) provide clear guidance
        return format_error_response(
            message=str(error),
            status_code=422,
            error_code="OCR_PROCESSING_ERROR",
            request=request,
            legacy_200_for_html=True,
        )


    except Exception as error:
        print("Analysis Error:", error)
        if extension == ".docx":
            try:
                check_docx_file(filepath)  # explains fake or oversized DOCX files
            except DocxReadError as docx_error:
                return format_error_response(
                    message=str(docx_error),
                    status_code=400,
                    error_code="INVALID_DOCX_FILE",
                    request=request,
                    legacy_200_for_html=True,
                )
        safe_msg = f"Unable to analyze this {file_type}. Please try another {file_type}."
        return format_error_response(
            message=safe_msg,
            status_code=422 if wants_json_response(request) else 200,
            error_code="ANALYSIS_FAILED",
            request=request,
            legacy_200_for_html=True,
        )

    finally:
        if filepath:
            remove_temp_file(filepath)
        try:
            file.close()
        except (OSError, ValueError):
            pass


@app.route("/compare-scored", methods=["GET", "POST"])
def compare_scored():
    context = {
        "max_job_length": MAX_JOB_DESCRIPTION_LENGTH,
        "selected_profile": request.form.get("scoring_profile", "default"),
        "job_description": "",
    }

    def upload_error(message, status):
        page = render_template("compare_scored.html", error=message, **context)
        return page, status

    if request.method == "GET":
        return render_template("compare_scored.html", **context)

    job_description = request.form.get("job_description", "").strip()
    if context["selected_profile"] not in SCORING_PROFILES:
        return upload_error("Select a valid shared scoring profile.", 400)
    context["job_description"] = job_description[:MAX_JOB_DESCRIPTION_LENGTH]
    if not job_description:
        return upload_error("Enter the shared job description.", 400)
    if len(job_description) > MAX_JOB_DESCRIPTION_LENGTH:
        return upload_error("The shared job description is too long.", 400)

    uploads = {}
    for version in ("before", "after"):
        label = version.title()
        file = request.files.get(f"{version}_resume")
        if not file or not file.filename.strip():
            return upload_error(f"{label} resume: select a file.", 400)
        extension = os.path.splitext(file.filename)[1].lower()
        if extension not in ALLOWED_EXTENSIONS:
            return upload_error(
                f"{label} resume: upload a PDF or DOCX file.", 415
            )
        size = file.stream.seek(0, os.SEEK_END)
        file.stream.seek(0)
        if size > MAX_RESUME_BYTES:
            return upload_error(
                f"{label} resume: the file exceeds the 10 MB limit.", 413
            )
        uploads[version] = (file, extension)

    results = {}
    for version, (file, extension) in uploads.items():
        label = version.title()
        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"], generate_secure_filename(extension)
        )
        try:
            file.save(filepath)
            result = analyze_version(filepath, job_description, version, profile_key=context["selected_profile"])
            if result is None:
                return upload_error(
                    f"{label} resume: no readable text was found.", 422
                )
            results[version] = result
        except (DocxReadError, OCRError) as error:
            return upload_error(f"{label} resume: {error}", 422)
        except Exception:
            app.logger.exception(
                "Comparison analysis failed for the %s resume", version
            )
            return upload_error(
                f"{label} resume: unable to read or analyze the file.", 422
            )
        finally:
            remove_temp_file(filepath)

    comparison = compare_versions(results["before"], results["after"])
    return render_template(
        "compare_scored.html", comparison=comparison, **results, **context
    )


@app.route("/download-report", methods=["POST"])
@app.route("/api/download-report", methods=["POST"])
def download_report():

    is_valid, report_dict, error_resp = validate_report_download(request)
    if not is_valid:
        return error_resp

    try:
        pdf_bytes = build_report(report_dict)
    except Exception as error:
        print("Report Error:", error)
        return format_error_response(
            message="Unable to create the report. Please analyze your resume again.",
            status_code=400,
            error_code="REPORT_GENERATION_FAILED",
            request=request,
            legacy_200_for_html=False,
        )

    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="resume-analysis-report.pdf"
    )


@app.route("/export-learning-plan", methods=["POST"])
def export_learning_plan():
    """Download the generated multi-week skill-gap learning plan as Markdown or JSON."""
    export_format = (request.form.get("format") or "markdown").strip().lower()
    raw_plan = request.form.get("plan_json", "")

    try:
        plan_data = json.loads(raw_plan)
        if not isinstance(plan_data, dict):
            raise ValueError("Plan payload must be a JSON object.")
    except Exception:
        return "Invalid learning plan data. Please run the analysis again.", 400

    if export_format in ("json",):
        content = export_learning_plan_json(plan_data)
        return send_file(
            io.BytesIO(content.encode("utf-8")),
            mimetype="application/json",
            as_attachment=True,
            download_name="skill-gap-learning-plan.json",
        )

    content = export_learning_plan_markdown(plan_data)
    return send_file(
        io.BytesIO(content.encode("utf-8")),
        mimetype="text/markdown; charset=utf-8",
        as_attachment=True,
        download_name="skill-gap-learning-plan.md",
    )
def _extract_optional_compare_upload(file_storage):
    """Safely extract text from an optional PDF/DOCX upload for comparison."""
    if not file_storage or not file_storage.filename:
        return None, None

    original_name = file_storage.filename
    extension = os.path.splitext(original_name)[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        return None, "Only PDF and DOCX files are allowed for resume comparison."

    safe_name = secure_filename(original_name)
    if not safe_name:
        return None, "Invalid filename."

    temp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{uuid.uuid4().hex}_{safe_name}")
    try:
        file_storage.save(temp_path)
        extracted = extract_resume_text(temp_path)
        return extracted or "", None
    except DocxReadError as error:
        return None, str(error)
    except Exception:
        return None, "Unable to read the uploaded file for comparison."
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
@app.route("/export-shortlist", methods=["POST"])
def export_shortlist_route():

    try:
        if request.is_json:
            payload = request.get_json(silent=False)
            candidates = payload.get("candidates")
            target_role = payload.get("target_role", "")
            fmt = payload.get("format", "csv")
        else:
            candidates = json.loads(request.form["candidates"])
            target_role = request.form.get("target_role", "")
            fmt = request.form.get("format", "csv")

        content_bytes, mimetype, download_name = export_shortlist(
            candidates,
            fmt=fmt,
            target_role=target_role,
        )
    except Exception as error:
        print("Shortlist Export Error:", error)
        return "Unable to export the shortlist report. Check input payload and format.", 400

    return send_file(
        io.BytesIO(content_bytes),
        mimetype=mimetype,
        as_attachment=True,
        download_name=download_name,
    )


@app.route("/integrity-check", methods=["POST"])
@app.route("/api/integrity-check", methods=["POST"])
def integrity_check_route():
    """Audit a resume for hidden text / invisible Unicode / injection.

    Accepts JSON {"text": ...}, a form field "text", or an uploaded
    .docx/.txt file under "resume". Advisory only; never modifies input.
    """
    try:
        text = None
        docx_bytes = None
        uploaded = request.files.get("resume")
        if uploaded is not None and uploaded.filename:
            ext = os.path.splitext(uploaded.filename)[1].lower()
            raw = uploaded.read()
            if ext == ".docx":
                docx_bytes = raw
            elif ext == ".txt":
                text = raw.decode("utf-8", errors="replace")
            else:
                return jsonify({
                    "error": "Upload a .docx or .txt file, or send resume text."
                }), 400
        elif request.is_json:
            payload = request.get_json(silent=True) or {}
            text = payload.get("text")
        else:
            text = request.form.get("text")
        result = audit_resume_integrity(text=text, docx_bytes=docx_bytes)
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception as error:
        print("Integrity Check Error:", error)
        return jsonify({
            "error": "Unable to audit this resume. Check the input and try again."
        }), 400
    return jsonify(result)

@app.route("/download-cover-letter", methods=["POST"])
def download_cover_letter():

    try:
        cover_letter_data = json.loads(request.form["cover_letter"])
        fmt = request.form.get("format", "txt")
        file_bytes, mimetype, download_name = export_cover_letter(cover_letter_data, fmt=fmt)
    except Exception as error:
        print("Cover Letter Export Error:", error)
        return "Unable to export the cover letter. Please analyze your resume again.", 400

    return send_file(
        io.BytesIO(file_bytes),
        mimetype=mimetype,
        as_attachment=True,
        download_name=download_name,
    )


@app.route("/download-multi-role-report", methods=["POST"])
def download_multi_role_report():

    try:
        payload = json.loads(request.form["multi_role_report"])
        if not isinstance(payload, dict):
            raise ValueError("Invalid multi-role report payload.")
        multi_role_data = payload.get("multi_role_match") if "multi_role_match" in payload else payload
        if not isinstance(multi_role_data, dict):
            raise ValueError("Missing multi_role_match data.")
        pdf_bytes = build_multi_role_pdf(multi_role_data, resume_score=payload.get("score"))
    except Exception as error:
        print("Multi-Role Report Error:", error)
        return "Unable to create the multi-role report. Please analyze your resume again.", 400
    return send_file(
        io.BytesIO(pdf_bytes), mimetype="application/pdf", as_attachment=True,
        download_name="multi-role-comparison-report.pdf",
    )


@app.route("/download-blind-resume", methods=["POST"])
def download_blind_resume():

    try:
        payload = json.loads(request.form["blind_report"])
        if not isinstance(payload, dict):
            raise ValueError("Invalid blind screening payload.")
        pdf_bytes = build_blind_screening_pdf(payload)
    except Exception as error:
        print("Blind Report Error:", error)
        return "Unable to create the blind-screening report. Please analyze your resume again.", 400
    return send_file(
        io.BytesIO(pdf_bytes), mimetype="application/pdf", as_attachment=True,
        download_name="blind-screening-resume.pdf",
    )

@app.route("/download-txt-report", methods=["POST"])
@app.route("/api/download-txt-report", methods=["POST"])
def download_txt_report():

    is_valid, report_dict, error_resp = validate_report_download(request)
    if not is_valid:
        return error_resp

    try:
        txt_content = build_txt_report(report_dict)
    except Exception as error:
        print("TXT Report Error:", error)
        return format_error_response(
            message="Unable to create the report. Please analyze your resume again.",
            status_code=400,
            error_code="REPORT_GENERATION_FAILED",
            request=request,
            legacy_200_for_html=False,
        )

    return send_file(
        io.BytesIO(txt_content.encode("utf-8")),
        mimetype="text/plain; charset=utf-8",
        as_attachment=True,
        download_name="resume-analysis-report.txt"
    )


@app.errorhandler(400)
def handle_bad_request(error):
    return format_error_response(
        message="Bad Request: The server could not understand the request.",
        status_code=400,
        error_code="BAD_REQUEST",
        request=request,
        legacy_200_for_html=False,
    )


@app.errorhandler(404)
def handle_not_found(error):
    return format_error_response(
        message="Resource not found.",
        status_code=404,
        error_code="NOT_FOUND",
        request=request,
        legacy_200_for_html=False,
    )


@app.errorhandler(405)
def handle_method_not_allowed(error):
    return format_error_response(
        message="Method not allowed.",
        status_code=405,
        error_code="METHOD_NOT_ALLOWED",
        request=request,
        legacy_200_for_html=False,
    )


@app.errorhandler(413)
def handle_payload_too_large(error):
    if request.path.startswith("/api/v1/"):
        return error_response(413, "PayloadTooLarge", "Uploaded file or request body exceeds size limit.")
    if request.endpoint == "compare":
        return render_template(
            "compare_scored.html",
            error=(
                "Before and After resumes exceed the combined upload limit. "
                "Select files of 10 MB or less each."
            ),
            max_job_length=MAX_JOB_DESCRIPTION_LENGTH,
            selected_profile="default",
            job_description="",
        ), 413
    return format_error_response(
        message="File size exceeds the 10 MB limit. Please upload a smaller file.",
        status_code=413,
        error_code="FILE_TOO_LARGE",
        request=request,
        legacy_200_for_html=False,
    )


@app.errorhandler(500)
def handle_server_error(error):
    return format_error_response(
        message="An internal server error occurred. Please try again later.",
        status_code=500,
        error_code="INTERNAL_SERVER_ERROR",
        request=request,
        legacy_200_for_html=False,
    )


def current_roadmap():
    migrate_legacy_roadmap()
    if session.get("roadmap_id"):
        return roadmap_store().get(session.get("roadmap_owner"), session["roadmap_id"])
    return None


def roadmap_store():
    return RoadmapStore(app.config["ROADMAP_DATABASE"])


def save_new_roadmap(roadmap):
    owner = session.get("roadmap_owner") or secrets.token_urlsafe(24)
    roadmap_id = roadmap_store().create(owner, roadmap)
    session["roadmap_owner"] = owner
    session["roadmap_id"] = roadmap_id
    return roadmap_id


def migrate_legacy_roadmap():
    legacy_roadmap = session.get("roadmap")
    if legacy_roadmap:
        # Move the legacy roadmap and saved progress out of the cookie.
        completed_ids = session.get("completed_tasks")
        if completed_ids is not None:
            calculate_roadmap_progress(legacy_roadmap, completed_ids)
        save_new_roadmap(legacy_roadmap)
        session.pop("roadmap")
        session.pop("completed_tasks", None)


@app.get("/roadmap")
@app.get("/roadmap/<roadmap_id>")
def view_roadmap(roadmap_id=None):
    """Open a roadmap owned by the current session."""
    if roadmap_id is None:
        migrate_legacy_roadmap()
        latest_id = session.get("roadmap_id")
        if latest_id:
            return redirect(url_for("view_roadmap", roadmap_id=latest_id))
        return redirect(url_for("home"))

    owner = session.get("roadmap_owner")
    roadmap = roadmap_store().get(owner, roadmap_id) if owner else None
    if roadmap is None:
        abort(404)

    return render_template(
        "roadmap.html", roadmap=roadmap, roadmap_id=roadmap_id
    )


@app.post("/roadmap/toggle")
def toggle_roadmap_task():
    """Save one task update on the roadmap named by the caller."""
    data = request.form
    if request.is_json:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(status="error", code="INVALID_REQUEST"), 400

    roadmap_id = data.get("roadmap_id")
    task_id = data.get("task_id")
    completed = data.get("completed")

    if not isinstance(roadmap_id, str) or not roadmap_id:
        return jsonify(status="error", code="INVALID_ROADMAP_ID"), 400
    if not isinstance(task_id, str) or not task_id:
        return jsonify(status="error", code="INVALID_TASK_ID"), 400
    if not request.is_json and completed in ("true", "false", "1", "0"):
        completed = completed in ("true", "1")
    if not isinstance(completed, bool):
        return jsonify(status="error", code="INVALID_COMPLETED"), 400

    owner = session.get("roadmap_owner")
    try:
        roadmap = (
            roadmap_store().set_completed(
                owner, roadmap_id, task_id, completed
            )
            if owner else None
        )
    except KeyError:
        return jsonify(status="error", code="INVALID_TASK_ID"), 400
    except (OSError, sqlite3.Error):
        app.logger.exception("Could not save roadmap progress")
        return jsonify(status="error", code="ROADMAP_SAVE_FAILED"), 503

    if roadmap is None:
        return jsonify(status="error", code="ROADMAP_NOT_FOUND"), 404

    return jsonify(
        status="success",
        task_id=task_id,
        completed=completed,
        completed_task_ids=[
            task["id"] for task in roadmap["all_tasks"] if task["completed"]
        ],
        completed_tasks=roadmap["completed_tasks"],
        total_tasks=roadmap["total_tasks"],
        completion_percentage=roadmap["completion_percentage"],
    )


def _read_uploaded_resume(uploaded_file):
    """Safely save, extract text and links from, and remove an uploaded resume file."""
    filename = uploaded_file.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Upload PDF or DOCX.")
    tmp_path = os.path.join(app.config["UPLOAD_FOLDER"], generate_secure_filename(ext))
    uploaded_file.save(tmp_path)
    try:
        document = extract_resume_document(tmp_path)
    finally:
        remove_temp_file(tmp_path)
    if not document.text.strip():
        raise ValueError(f"No readable text found in {filename}.")
    return document


@app.route("/compare-revisions", methods=["GET", "POST"])
def compare_revisions():
    """Compare baseline (v1) and revised (v2) resumes as HTML UI or JSON API."""
    if request.method == "GET":
        return render_template(
            "compare_revisions.html",
            resume_v1="",
            resume_v2="",
            job_description="",
            diff_result=None,
            error_message=None,
        )

    # Preserve the existing scored-comparison POST workflow.
    if (
        "before_resume" in request.files
        or "after_resume" in request.files
        or "before_resume" in request.form
        or "after_resume" in request.form
    ):
        return compare_scored()

    # Preserve the existing analysis-comparison JSON workflow.
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        if "baseline_text" in payload or "revised_text" in payload:
            try:
                baseline_session = session.get("last_analysis_snapshot")
                text_a = str(payload.get("baseline_text") or "")
                text_b = str(payload.get("revised_text") or "")

                if not text_a.strip() and baseline_session:
                    snap_a = dict(baseline_session)
                    snap_a["roadmap"] = current_roadmap()
                else:
                    snap_a = build_analysis_snapshot(text_a)

                snap_b = build_analysis_snapshot(text_b)
                comparison = compare_resume_analyses(snap_a, snap_b)

                return jsonify({
                    "status": "success",
                    "comparison": comparison,
                }), 200
            except Exception as exc:
                return jsonify({
                    "status": "error",
                    "error": str(exc),
                }), 400

    is_json_request = request.is_json or (
        request.args.get("format") == "json"
        or "application/json" in request.headers.get("Accept", "")
    )

    if request.is_json:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON payload."}), 400
        v1_text = str(payload.get("resume_v1") or "")
        v2_text = str(payload.get("resume_v2") or "")
        jd_text = str(payload.get("job_description") or "")[:MAX_JOB_DESCRIPTION_LENGTH]
        diff_result = compare_resume_revisions(v1_text, v2_text, job_description=jd_text)
        return jsonify(diff_result), 200

    v1_text = request.form.get("resume_v1", "")
    v2_text = request.form.get("resume_v2", "")
    jd_text = request.form.get("job_description", "")[:MAX_JOB_DESCRIPTION_LENGTH]

    uploaded_v1, err_v1 = _extract_optional_compare_upload(request.files.get("file_v1"))
    if err_v1:
        if is_json_request:
            return jsonify({"error": err_v1}), 400
        return render_template(
            "compare_revisions.html",
            resume_v1=v1_text,
            resume_v2=v2_text,
            job_description=jd_text,
            diff_result=None,
            error_message=err_v1,
        ), 400

    uploaded_v2, err_v2 = _extract_optional_compare_upload(request.files.get("file_v2"))
    if err_v2:
        if is_json_request:
            return jsonify({"error": err_v2}), 400
        return render_template(
            "compare_revisions.html",
            resume_v1=v1_text,
            resume_v2=v2_text,
            job_description=jd_text,
            diff_result=None,
            error_message=err_v2,
        ), 400

    if uploaded_v1 is not None:
        v1_text = uploaded_v1
    if uploaded_v2 is not None:
        v2_text = uploaded_v2

    # When launched via "Simulate Text Revision" from result.html, prefill v2 with v1 for quick editing
    if request.form.get("prefill_only") == "1":
        return render_template(
            "compare_revisions.html",
            resume_v1=v1_text,
            resume_v2=v2_text or v1_text,
            job_description=jd_text,
            diff_result=None,
            error_message=None,
        )

    diff_result = compare_resume_revisions(v1_text, v2_text, job_description=jd_text)

    if is_json_request:
        return jsonify(diff_result), 200

    return render_template(
        "compare_revisions.html",
        resume_v1=v1_text,
        resume_v2=v2_text,
        job_description=jd_text,
        diff_result=diff_result,
        error_message=None,
    )


@app.route("/compare-benchmark", methods=["GET", "POST"])
def compare_benchmark():
    """Benchmark a revised resume against an uploaded original or the last analysis."""
    owner = session.get("roadmap_owner")
    baseline = roadmap_store().get_analysis(owner) if owner else None

    def render_page(comparison=None, error=None):
        return render_template(
            "compare_benchmark.html",
            comparison=comparison,
            comparison_json=json.dumps(comparison) if comparison else "",
            has_session_baseline=bool(baseline),
            error=error,
        )

    if request.method == "GET":
        return render_page()

    try:
        text_a, links_a, links_b = "", None, None
        if request.is_json:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                raise ValueError("Invalid JSON payload.")
            text_a = str(payload.get("baseline_text") or "")
            text_b = str(payload.get("revised_text") or "")
            if not text_b.strip():
                raise ValueError("Please provide the revised resume text (Version B).")
        else:
            file_a = request.files.get("resume_a")
            file_b = request.files.get("resume_b")
            if not file_b or not file_b.filename:
                raise ValueError("Please upload a revised resume (Version B) to compare.")
            if file_a and file_a.filename:
                original = _read_uploaded_resume(file_a)
                text_a, links_a = original.text, original.links
            revised = _read_uploaded_resume(file_b)
            text_b, links_b = revised.text, revised.links

        if text_a.strip():
            snap_a = build_analysis_snapshot(text_a, links_a)
        elif baseline:
            snap_a = {**baseline, "roadmap": current_roadmap()}
        else:
            raise ValueError("Please upload an original resume (Version A) or analyze a resume first.")
        # Both versions need the same profile, or the score change is meaningless.
        snap_b = build_analysis_snapshot(text_b, links_b, snap_a["scoring_profile"])
        comparison = compare_resume_analyses(snap_a, snap_b)
    except Exception as exc:
        if isinstance(exc, (ValueError, DocxReadError, OCRError)):
            message = str(exc)
        else:
            app.logger.exception("Benchmark comparison failed")
            message = "Unable to compare these resumes. Please check both files and try again."
        if wants_json_response(request):
            return jsonify({"status": "error", "error": message}), 400
        return render_page(error=message), 400

    if wants_json_response(request):
        return jsonify({"status": "success", "comparison": comparison}), 200
    return render_page(comparison)


@app.route("/download-comparison-report", methods=["POST"])
def download_comparison_report():
    """Export the comparison progress report as PDF or TXT."""
    raw_json = request.form.get("comparison_json") or (request.json.get("comparison_json") if request.is_json and request.json else "")
    fmt = (request.form.get("format") or (request.json.get("format") if request.is_json and request.json else "pdf") or "pdf").lower()
    try:
        comparison = json.loads(raw_json) if isinstance(raw_json, str) and raw_json.strip() else {}
    except json.JSONDecodeError:
        return jsonify({"error": "Invalid comparison payload"}), 400

    if not comparison:
        return jsonify({"error": "Missing comparison payload"}), 400

    if fmt == "txt":
        txt_body = build_comparison_txt_report(comparison)
        return send_file(
            io.BytesIO(txt_body.encode("utf-8")),
            mimetype="text/plain",
            as_attachment=True,
            download_name="resume_comparison_report.txt",
        )

    pdf_bytes = build_comparison_report(comparison)
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="resume_comparison_report.pdf",
    )


def _extract_uploaded_resume_for_compare(file_storage, extension):
    """Save an uploaded resume to a temp file, extract its text, and clean up."""
    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        generate_secure_filename(extension),
    )
    try:
        file_storage.save(filepath)
        text = extract_resume_text(filepath)
        return text, filepath
    finally:
        remove_temp_file(filepath)
        try:
            file_storage.close()
        except (OSError, ValueError):
            pass


@app.route("/compare-versions", methods=["GET", "POST"])
@app.route("/api/compare", methods=["POST"])
def compare_versions_route():
    """Compare two resume versions (Before vs. After) side by side."""
    if request.method == "GET":
        return render_template("compare_versions.html", comparison=None, error=None)

    valid_v1, file_v1, ext_v1, err_v1 = validate_resume_upload(
        request,
        field_name="resume_v1",
        missing_message="Please upload the baseline (Before / v1) resume.",
    )
    if not valid_v1:
        if wants_json_response(request):
            return err_v1
        return render_template("compare_versions.html", comparison=None, error=err_v1[0]), 400

    valid_v2, file_v2, ext_v2, err_v2 = validate_resume_upload(
        request,
        field_name="resume_v2",
        missing_message="Please upload the updated (After / v2) resume.",
    )
    if not valid_v2:
        if wants_json_response(request):
            return err_v2
        return render_template("compare_versions.html", comparison=None, error=err_v2[0]), 400

    try:
        text_v1, _ = _extract_uploaded_resume_for_compare(file_v1, ext_v1)
        text_v2, _ = _extract_uploaded_resume_for_compare(file_v2, ext_v2)

        if not text_v1.strip() or not text_v2.strip():
            empty_label = "Before (v1)" if not text_v1.strip() else "After (v2)"
            msg = f"No readable text found in the {empty_label} resume."
            if wants_json_response(request):
                return format_error_response(
                    message=msg,
                    status_code=422,
                    error_code="EMPTY_DOCUMENT_TEXT",
                    request=request,
                )
            return render_template("compare_versions.html", comparison=None, error=msg), 422

        label_v1 = file_v1.filename or "Before (v1)"
        label_v2 = file_v2.filename or "After (v2)"
        comparison = compare_resume_versions(
            text_v1,
            text_v2,
            label_before=label_v1,
            label_after=label_v2,
        )

        if wants_json_response(request):
            return jsonify({"status": "success", "comparison": comparison}), 200

        return render_template("compare_versions.html", comparison=comparison, error=None)

    except (DocxReadError, PackageNotFoundError) as error:
        msg = (
            "One of the uploaded files is not a valid DOCX document."
            if isinstance(error, PackageNotFoundError)
            else str(error)
        )
        if wants_json_response(request):
            return format_error_response(
                message=msg,
                status_code=400,
                error_code="INVALID_DOCX_FILE",
                request=request,
            )
        return render_template("compare_versions.html", comparison=None, error=msg), 400

    except OCRError as error:
        if wants_json_response(request):
            return format_error_response(
                message=str(error),
                status_code=422,
                error_code="OCR_PROCESSING_ERROR",
                request=request,
            )
        return render_template("compare_versions.html", comparison=None, error=str(error)), 422

    except Exception as error:
        print("Comparison Error:", error)
        msg = "Unable to compare these resumes. Please verify both files and try again."
        if wants_json_response(request):
            return format_error_response(
                message=msg,
                status_code=422,
                error_code="COMPARISON_FAILED",
                request=request,
            )
        return render_template("compare_versions.html", comparison=None, error=msg), 422


if __name__ == "__main__":

    url = "http://127.0.0.1:5000"
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")

    threading.Timer(
        1.5,
        lambda: webbrowser.open_new(url)
    ).start()

    app.run(debug=debug_mode, use_reloader=False)
