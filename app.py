import io
import uuid
from werkzeug.utils import secure_filename
from analyzer.api_v1 import api_v1, error_response
from analyzer.resume_comparator import compare_resumes as compare_resume_versions
from analyzer.revision_diff import compare_resume_revisions
from itertools import zip_longest
import json
import os
import secrets
import sqlite3
import threading
import webbrowser

from docx.opc.exceptions import PackageNotFoundError
from flask import (
    Flask, Request, abort, jsonify, redirect, render_template, request,
    send_file, session, url_for,
)
from analyzer.embedding_cache import embedding_scope
from analyzer.learning_planner import export_learning_plan_json, export_learning_plan_markdown
from analyzer.analysis_pipeline import analyze_resume
from analyzer.analyzer_runner import AnalyzerRunner
from analyzer.anonymizer import build_blind_screening_pdf

from analyzer.docx_reader import DocxReadError, check_docx_file

from analyzer.resume_extractor import extract_resume_text, extract_resume_document
from analyzer.ocr import OCRError
from analyzer.resume_comparison import analyze_version, compare_versions
from analyzer.cover_letter_generator import export_cover_letter, generate_cover_letter
from analyzer.batch_matcher import build_multi_role_pdf
from analyzer.shortlist_exporter import export_shortlist
from analyzer.resume_integrity import audit_resume_integrity
from analyzer.report_generator import (
    build_comparison_report,
    build_comparison_txt_report,
    build_report,
    build_txt_report,
)
from analyzer.version_comparator import build_analysis_snapshot, compare_resume_analyses
from analyzer.validator import (
    ALLOWED_EXTENSIONS,
    MAX_JOB_DESCRIPTION_LENGTH,
    format_error_response,
    validate_report_download,
    validate_resume_upload,
    wants_json_response,
)
from analyzer.skill_gap_analyzer import get_supported_roles
from analyzer.roadmap_generator import calculate_roadmap_progress
from analyzer.roadmap_store import RoadmapStore
from analyzer.temp_manager import (
    DEFAULT_TEMP_DIR,
    cleanup_stale_temp_files,
    generate_secure_filename,
    get_temp_upload_dir,
    remove_temp_file,
)


MAX_RESUME_BYTES = 10 * 1024 * 1024


class ResumeRequest(Request):
    @property
    def max_content_length(self):
        # Allow both files and the multipart form overhead.
        if self.endpoint == "compare":
            return 2 * MAX_RESUME_BYTES + 1024 * 1024
        return super().max_content_length


app = Flask(__name__)
app.register_blueprint(api_v1)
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

        runner = AnalyzerRunner()
        run = runner.run
        document = run("document", extract_resume_document, filepath)
        resume_text = document.text

        if not resume_text.strip():
            msg = f"No readable text found in this {file_type}."
            return format_error_response(
                message=msg,
                status_code=422 if wants_json_response(request) else 200,
                error_code="EMPTY_DOCUMENT_TEXT",
                request=request,
                legacy_200_for_html=True,
            )

        inputs = request.get_json() if request.is_json else request.form
        job_description = str(inputs.get("job_description") or "")[:MAX_JOB_DESCRIPTION_LENGTH]
        target_role = str(inputs.get("target_role") or "").strip() or None

        role_titles = request.form.getlist("target_role_titles[]")
        role_jds = request.form.getlist("target_role_jds[]")
        target_roles = [
            {"role_name": title.strip(), "job_description": jd[:MAX_JOB_DESCRIPTION_LENGTH]}
            for title, jd in zip_longest(role_titles, role_jds, fillvalue="")
            if jd and jd.strip()
        ]
        raw_weeks = str(inputs.get("plan_weeks", "")).strip()
        context = analyze_resume(
            document, filepath, job_description=job_description, target_role=target_role,
            plan_weeks=int(raw_weeks) if raw_weeks in ("4", "8") else None,
            target_roles=target_roles, runner=runner, profile_key=inputs.get("scoring_profile", "auto"),
        )
        roadmap_id = run("roadmap_storage", _persist_roadmap, context.results["roadmap"],
                         requires=("roadmap",))
        if not roadmap_id:
            session.pop("roadmap_id", None)
        snapshot = context.snapshot()
        if snapshot is None:
            session.pop("last_analysis_snapshot", None)
        else:
            session["last_analysis_snapshot"] = snapshot

        if wants_json_response(request):
            return jsonify(context.api_payload(roadmap_id)), 200

        cover_letter = run(
            "cover_letter", generate_cover_letter, resume_text=resume_text,
            found_skills=context.skills, resume_sections=context.sections,
            job_match=context.results["job_match"], job_description=job_description,
            requires=("skills", "resume_sections", "job_match"),
        )
        return render_template(
            "result.html", **context.template_data(roadmap_id),
            learning_plan_json=export_learning_plan_json(context.results["learning_plan"])
            if context.results.get("learning_plan") else "",
            cover_letter=cover_letter, cover_letter_json=json.dumps(cover_letter),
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
        app.logger.error("Analysis failed (%s)", type(error).__name__)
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


@app.route("/compare", methods=["GET", "POST"])
def compare():
    context = {
        "max_job_length": MAX_JOB_DESCRIPTION_LENGTH,
        "job_description": "",
    }

    def upload_error(message, status):
        page = render_template("compare.html", error=message, **context)
        return page, status

    if request.method == "GET":
        return render_template("compare.html", **context)

    job_description = request.form.get("job_description", "").strip()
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
            result = analyze_version(filepath, job_description, version)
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
        "compare.html", comparison=comparison, **results, **context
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
            "compare.html",
            error=(
                "Before and After resumes exceed the combined upload limit. "
                "Select files of 10 MB or less each."
            ),
            max_job_length=MAX_JOB_DESCRIPTION_LENGTH,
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


def _persist_roadmap(roadmap):
    migrate_legacy_roadmap()
    return save_new_roadmap(roadmap)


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


def _extract_uploaded_resume_text(uploaded_file) -> str:
    """Safely save, extract text from, and remove a temporary uploaded resume file."""
    filename = uploaded_file.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Upload PDF or DOCX.")
    tmp_path = os.path.join(app.config["UPLOAD_FOLDER"], generate_secure_filename(ext))
    uploaded_file.save(tmp_path)
    try:
        return extract_resume_text(tmp_path)
    finally:
        remove_temp_file(tmp_path)


@app.route("/compare", methods=["GET", "POST"])
def compare_resumes():
    """Compare baseline (v1) and revised (v2) resumes as HTML UI or JSON API."""
    if request.method == "GET":
        return render_template(
            "compare.html",
            resume_v1="",
            resume_v2="",
            job_description="",
            diff_result=None,
            error_message=None,
        )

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
            "compare.html",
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
            "compare.html",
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
            "compare.html",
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
        "compare.html",
        resume_v1=v1_text,
        resume_v2=v2_text,
        job_description=jd_text,
        diff_result=diff_result,
        error_message=None,
    )
    """Compare two resume versions or benchmark a revised upload against the active session."""
    baseline_session = session.get("last_analysis_snapshot")

    if request.method == "GET":
        return render_template(
            "compare.html",
            comparison=None,
            comparison_json="",
            has_session_baseline=bool(baseline_session),
            error=None,
        )

    try:
        if request.is_json and request.json:
            text_a = str(request.json.get("baseline_text") or "")
            text_b = str(request.json.get("revised_text") or "")
            if not text_a.strip() and baseline_session:
                snap_a = dict(baseline_session)
                snap_a["roadmap"] = current_roadmap()
            else:
                snap_a = build_analysis_snapshot(text_a)
            snap_b = build_analysis_snapshot(text_b)
        else:
            file_a = request.files.get("resume_a")
            file_b = request.files.get("resume_b")
            if not file_b or not file_b.filename:
                raise ValueError("Please upload a revised resume (Version B) to compare.")

            if file_a and file_a.filename:
                text_a = _extract_uploaded_resume_text(file_a)
                snap_a = build_analysis_snapshot(text_a)
            elif baseline_session:
                snap_a = dict(baseline_session)
                snap_a["roadmap"] = current_roadmap()
            else:
                raise ValueError("Please upload an original resume (Version A) or analyze a resume first.")

            text_b = _extract_uploaded_resume_text(file_b)
            snap_b = build_analysis_snapshot(text_b)

        comparison = compare_resume_analyses(snap_a, snap_b)
        if wants_json_response(request):
            return jsonify({"status": "success", "comparison": comparison}), 200

        return render_template(
            "compare.html",
            comparison=comparison,
            comparison_json=json.dumps(comparison),
            has_session_baseline=bool(baseline_session),
            error=None,
        )
    except Exception as exc:
        if wants_json_response(request):
            return jsonify({"status": "error", "error": str(exc)}), 400
        return render_template(
            "compare.html",
            comparison=None,
            comparison_json="",
            has_session_baseline=bool(baseline_session),
            error=str(exc),
        ), 400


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
