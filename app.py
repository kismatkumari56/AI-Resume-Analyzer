import io
import json
import os
import secrets
import threading
import webbrowser

from docx.opc.exceptions import PackageNotFoundError
from flask import Flask, jsonify, redirect, render_template, request, send_file, session

from analyzer.docx_reader import DocxReadError, check_docx_file
from analyzer.job_matcher import match_resume_to_job
from analyzer.ocr import OCRError
from analyzer.pipeline import EmptyResumeTextError, run_analysis_pipeline
from analyzer.report_generator import build_report, build_txt_report
from analyzer.resume_extractor import extract_resume_text
from analyzer.resume_scorer import calculate_resume_score
from analyzer.roadmap_generator import calculate_roadmap_progress
from analyzer.section_detector import extract_sections
from analyzer.skill_gap_analyzer import get_supported_roles
from analyzer.temp_manager import (
    DEFAULT_TEMP_DIR,
    cleanup_stale_temp_files,
    generate_secure_filename,
    get_temp_upload_dir,
    remove_temp_file,
)
from analyzer.validator import (
    ALLOWED_EXTENSIONS,
    MAX_JOB_DESCRIPTION_LENGTH,
    format_error_response,
    validate_report_download,
    validate_resume_upload,
    wants_json_response,
)


app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)

app.config["UPLOAD_FOLDER"] = os.environ.get("RESUME_UPLOAD_FOLDER", DEFAULT_TEMP_DIR)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Ensure dedicated temporary upload directory exists with restricted permissions
get_temp_upload_dir(app.config["UPLOAD_FOLDER"])
cleanup_stale_temp_files(app.config["UPLOAD_FOLDER"])


@app.route("/")
def home():
    return render_template("index.html", supported_roles=get_supported_roles())


@app.route("/analyze", methods=["POST"])
@app.route("/api/analyze", methods=["POST"])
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
        # Save the uploaded resume.
        file.save(filepath)

        # Extract text using the centralized format dispatcher.
        resume_text = extract_resume_text(filepath)

        if not resume_text.strip():
            msg = f"No readable text found in this {file_type}."
            return format_error_response(
                message=msg,
                status_code=422 if wants_json_response(request) else 200,
                error_code="EMPTY_DOCUMENT_TEXT",
                request=request,
                legacy_200_for_html=True,
            )

        # Acquire optional request parameters
        if request.is_json and request.json:
            job_description = request.json.get("job_description", "")
            raw_role = request.json.get("target_role", "")
        else:
            job_description = request.form.get("job_description", "")
            raw_role = request.form.get("target_role", "")

        job_description = str(job_description or "")[:MAX_JOB_DESCRIPTION_LENGTH]
        target_role = str(raw_role or "").strip() or None

        # Delegate analysis orchestration to the shared, request-scoped pipeline
        pipeline_result = run_analysis_pipeline(
            resume_text=resume_text,
            filepath=filepath,
            job_description=job_description,
            target_role=target_role,
            hooks={
                "extract_sections": extract_sections,
                "calculate_resume_score": calculate_resume_score,
                "match_resume_to_job": match_resume_to_job,
            },
        )

        found_skills = pipeline_result["found_skills"]
        suggestions = pipeline_result["suggestions"]
        resume_score = pipeline_result["resume_score"]
        score_breakdown = pipeline_result["score_breakdown"]
        category_details = pipeline_result["category_details"]
        overall_explanation = pipeline_result["overall_explanation"]
        scoring_formula = pipeline_result["scoring_formula"]
        improvement_areas = pipeline_result["improvement_areas"]
        recommendations = pipeline_result["recommendations"]
        keyword_analysis = pipeline_result["keyword_analysis"]
        ats_result = pipeline_result["ats_result"]
        section_quality = pipeline_result["section_quality"]
        project_analysis = pipeline_result["project_analysis"]
        action_verb_analysis = pipeline_result["action_verb_analysis"]
        readability_analysis = pipeline_result["readability_analysis"]
        timeline_analysis = pipeline_result["timeline_analysis"]
        certifications = pipeline_result["certifications"]
        achievements = pipeline_result["achievements"]
        job_match = pipeline_result["job_match"]
        duplicate_analysis = pipeline_result["duplicate_analysis"]
        skill_gap = pipeline_result["skill_gap"]
        roadmap = pipeline_result["roadmap"]
        resume_sections = pipeline_result["resume_sections"]
        extracted_links = pipeline_result["extracted_links"]
        report = pipeline_result["report"]

        session["roadmap"] = roadmap
        session["completed_tasks"] = []


        print("\n========== RESUME ANALYSIS ==========")
        print("DETECTED SKILLS:", found_skills)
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
                "skills": found_skills,
                "skill_count": len(found_skills),
                "suggestions": suggestions,
                "recommendations": recommendations,
                "ats_result": ats_result,
                "job_match": job_match,
                "keyword_analysis": keyword_analysis,
                "section_quality": section_quality,
                "project_analysis": project_analysis,
                "action_verbs": action_verb_analysis,
                "readability": readability_analysis,
                "timeline": timeline_analysis,
                "certifications": certifications,
                "achievements": achievements,
                "duplicate_analysis": duplicate_analysis,
                "skill_gap": skill_gap,
                "roadmap": roadmap,
                "resume_sections": resume_sections,
                "extracted_links": extracted_links,
                "report": report,
            }), 200

        # Display Results
        return render_template(
            "result.html",
            found_skills=found_skills,
            suggestions=suggestions,
            skill_count=len(found_skills),
            resume_text=resume_text,
            resume_score=resume_score,
            score_breakdown=score_breakdown,

            category_details=category_details,
            overall_explanation=overall_explanation,
            scoring_formula=scoring_formula,
            improvement_areas=improvement_areas,

            recommendations=recommendations,
            keyword_analysis=keyword_analysis,
            ats_result=ats_result,
            section_quality=section_quality,
            project_analysis=project_analysis,
            action_verb_analysis=action_verb_analysis,
            readability_analysis=readability_analysis,
            timeline_analysis=timeline_analysis,
            resume_sections=resume_sections,
            certifications=certifications,
            achievements=achievements,
            job_match=job_match,
            duplicate_analysis=duplicate_analysis,
            skill_gap=skill_gap,
            supported_roles=get_supported_roles(),
            selected_role=target_role,
            roadmap=roadmap,
            extracted_links=extracted_links,
            report_json=json.dumps(report)
        )


    except EmptyResumeTextError:
        msg = f"No readable text found in this {file_type}."
        return format_error_response(
            message=msg,
            status_code=422 if wants_json_response(request) else 200,
            error_code="EMPTY_DOCUMENT_TEXT",
            request=request,
            legacy_200_for_html=True,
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
@app.route("/roadmap", methods=["GET"])
def view_roadmap():
    """View the interactive resume improvement roadmap for the current session."""
    roadmap = session.get("roadmap")
    if not roadmap:
        return redirect("/")

    return render_template("roadmap.html", roadmap=roadmap)


@app.route("/roadmap/toggle", methods=["POST"])
def toggle_roadmap_task():
    """Toggle a roadmap task's completed state and update session progress."""
    roadmap = session.get("roadmap")
    if not roadmap:
        return jsonify({"error": "No roadmap in session"}), 404

    data = request.get_json(silent=True) or request.form
    task_id = data.get("task_id")
    completed = data.get("completed")

    valid_task_ids = {t.get("id") for t in roadmap.get("all_tasks", []) if t.get("id")}
    if not task_id or task_id not in valid_task_ids:
        return jsonify({
            "status": "error",
            "error": "Invalid or missing roadmap task_id.",
            "code": "INVALID_TASK_ID",
        }), 400

    if isinstance(completed, str):
        completed = completed.lower() in ("true", "1", "yes")
    completed = bool(completed)

    completed_tasks = set(session.get("completed_tasks", []))
    if completed:
        completed_tasks.add(task_id)
    else:
        completed_tasks.discard(task_id)

    session["completed_tasks"] = list(completed_tasks)
    roadmap = calculate_roadmap_progress(roadmap, completed_tasks)
    session["roadmap"] = roadmap

    return jsonify({
        "status": "success",
        "task_id": task_id,
        "completed": completed,
        "completed_tasks": roadmap["completed_tasks"],
        "total_tasks": roadmap["total_tasks"],
        "completion_percentage": roadmap["completion_percentage"],
    })


if __name__ == "__main__":

    url = "http://127.0.0.1:5000"
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")

    threading.Timer(
        1.5,
        lambda: webbrowser.open_new(url)
    ).start()

    app.run(debug=debug_mode, use_reloader=False)