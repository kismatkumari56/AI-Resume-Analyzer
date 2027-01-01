"""Versioned JSON REST API (v1) with OpenAPI 3.0 Schema & Rate Limiting (Issue #160).

Mounted at `/api/v1` via Flask Blueprint without modifying existing HTML routes.
Exposes:
- GET  /api/v1/health
- GET  /api/v1/openapi.json
- POST /api/v1/analyze
- POST /api/v1/match
"""

from collections import deque
from datetime import datetime, timezone
import importlib.util
import os
import threading
import time
import uuid
from typing import Any, Deque, Dict, List, Optional, Tuple

from flask import Blueprint, current_app, g, jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from analyzer.ats_checker import analyze_ats
from analyzer.docx_reader import DocxReadError
from analyzer.job_matcher import match_resume_to_job
from analyzer.keyword_analyzer import analyze_keywords
from analyzer.resume_extractor import UnsupportedFileFormatError, extract_resume_text
from analyzer.resume_scorer import calculate_resume_score
from analyzer.section_detector import extract_sections
from analyzer.skills_extractor import extract_skills, get_suggestions
from analyzer.suggestions import generate_recommendations

API_VERSION = "v1"
ALLOWED_EXTENSIONS = {".pdf", ".docx"}
MAX_TEXT_INPUT_CHARS = 150000
MAX_JD_CHARS = 20000


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = {}

    def check(
        self,
        key: str,
        max_requests: int,
        window_seconds: int,
        now: Optional[float] = None,
    ) -> Tuple[bool, int, int]:
        """Record request if allowed; returns (allowed, remaining, reset_seconds)."""
        ts = time.monotonic() if now is None else now
        cutoff = ts - window_seconds

        with self._lock:
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= max_requests:
                oldest = bucket[0]
                retry_after = max(1, int(window_seconds - (ts - oldest)) + 1)
                return False, 0, retry_after

            bucket.append(ts)
            remaining = max(0, max_requests - len(bucket))
            oldest = bucket[0] if bucket else ts
            reset_in = max(1, int(window_seconds - (ts - oldest)))
            return True, remaining, reset_in

    def reset(self) -> None:
        """Clear all tracked client buckets (useful for test isolation)."""
        with self._lock:
            self._hits.clear()


rate_limiter = SlidingWindowRateLimiter()
api_v1 = Blueprint("api_v1", __name__, url_prefix="/api/v1")


def error_response(code: int, error_type: str, message: str, headers: Optional[Dict[str, str]] = None):
    """Build a consistent JSON error envelope without exposing internal details."""
    body = {
        "api_version": API_VERSION,
        "status": "error",
        "error": {
            "code": code,
            "type": error_type,
            "message": message,
        },
    }
    resp = jsonify(body)
    resp.status_code = code
    if headers:
        for k, v in headers.items():
            resp.headers[k] = v
    return resp


def success_response(data: Dict[str, Any], status_code: int = 200):
    """Build a consistent JSON success envelope."""
    resp = jsonify({
        "api_version": API_VERSION,
        "status": "success",
        "data": data,
    })
    resp.status_code = status_code
    return resp


def _is_module_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def build_openapi_spec() -> Dict[str, Any]:
    """Generate OpenAPI 3.0.3 schema describing all /api/v1 endpoints and envelopes."""
    error_schema = {
        "type": "object",
        "required": ["api_version", "status", "error"],
        "properties": {
            "api_version": {"type": "string", "example": "v1"},
            "status": {"type": "string", "example": "error"},
            "error": {
                "type": "object",
                "required": ["code", "type", "message"],
                "properties": {
                    "code": {"type": "integer", "example": 400},
                    "type": {"type": "string", "example": "BadRequest"},
                    "message": {"type": "string"},
                },
            },
        },
    }

    std_errors = {
        "400": {"description": "Invalid request payload or unreadable document", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorEnvelope"}}}},
        "413": {"description": "Request payload or uploaded file too large", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorEnvelope"}}}},
        "415": {"description": "Unsupported media type or file extension", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorEnvelope"}}}},
        "429": {"description": "Rate limit exceeded", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorEnvelope"}}}},
        "500": {"description": "Internal processing error", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ErrorEnvelope"}}}},
    }

    return {
        "openapi": "3.0.3",
        "info": {
            "title": "AI Resume Analyzer REST API",
            "version": "1.0.0",
            "description": "Versioned JSON API for programmatic resume parsing, ATS diagnostics, and job description matching.",
        },
        "paths": {
            "/api/v1/health": {
                "get": {
                    "summary": "Service and dependency health check",
                    "responses": {
                        "200": {
                            "description": "Service diagnostics and dependency status",
                            "content": {"application/json": {"schema": {"type": "object"}}},
                        }
                    },
                }
            },
            "/api/v1/openapi.json": {
                "get": {
                    "summary": "Retrieve OpenAPI 3.0.3 specification",
                    "responses": {
                        "200": {
                            "description": "OpenAPI JSON document",
                            "content": {"application/json": {"schema": {"type": "object"}}},
                        }
                    },
                }
            },
            "/api/v1/analyze": {
                "post": {
                    "summary": "Analyze a resume (PDF/DOCX upload or raw text) with optional job description",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "multipart/form-data": {
                                "schema": {
                                    "type": "object",
                                    "required": ["resume"],
                                    "properties": {
                                        "resume": {"type": "string", "format": "binary"},
                                        "job_description": {"type": "string"},
                                    },
                                }
                            },
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/AnalyzeTextRequest"}
                            },
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Structured resume analysis report",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/SuccessEnvelope"}}},
                        },
                        **std_errors,
                    },
                }
            },
            "/api/v1/match": {
                "post": {
                    "summary": "Match candidate skills or resume text against a job description",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": "#/components/schemas/MatchRequest"}
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Job compatibility breakdown",
                            "content": {"application/json": {"schema": {"$ref": "#/components/schemas/SuccessEnvelope"}}},
                        },
                        **{k: v for k, v in std_errors.items() if k != "413" or True},
                    },
                }
            },
        },
        "components": {
            "schemas": {
                "AnalyzeTextRequest": {
                    "type": "object",
                    "required": ["resume_text"],
                    "properties": {
                        "resume_text": {"type": "string", "minLength": 1},
                        "job_description": {"type": "string"},
                    },
                },
                "MatchRequest": {
                    "type": "object",
                    "required": ["job_description"],
                    "properties": {
                        "job_description": {"type": "string", "minLength": 1},
                        "skills": {"type": "array", "items": {"type": "string"}},
                        "resume_text": {"type": "string"},
                    },
                },
                "SuccessEnvelope": {
                    "type": "object",
                    "required": ["api_version", "status", "data"],
                    "properties": {
                        "api_version": {"type": "string", "example": "v1"},
                        "status": {"type": "string", "example": "success"},
                        "data": {"type": "object"},
                    },
                },
                "ErrorEnvelope": error_schema,
            }
        },
    }


@api_v1.before_request
def _enforce_rate_limit():
    """Apply sliding-window rate limiting to compute-intensive analysis endpoints."""
    g.rate_limit_headers = {}
    if request.endpoint in ("api_v1.health", "api_v1.openapi_spec"):
        return None

    if not current_app.config.get("API_V1_RATE_LIMIT_ENABLED", True):
        return None

    max_reqs = int(current_app.config.get("API_V1_RATE_LIMIT_MAX_REQUESTS", 60))
    window_secs = int(current_app.config.get("API_V1_RATE_LIMIT_WINDOW_SECONDS", 60))
    client_key = f"{request.remote_addr or 'unknown'}:{request.endpoint or 'api_v1'}"

    allowed, remaining, reset_in = rate_limiter.check(
        key=client_key,
        max_requests=max_reqs,
        window_seconds=window_secs,
    )
    g.rate_limit_headers = {
        "X-RateLimit-Limit": str(max_reqs),
        "X-RateLimit-Remaining": str(remaining),
        "X-RateLimit-Reset": str(reset_in),
    }

    if not allowed:
        return error_response(
            429,
            "TooManyRequests",
            f"Rate limit exceeded. Try again in {reset_in} seconds.",
            headers={**g.rate_limit_headers, "Retry-After": str(reset_in)},
        )
    return None


@api_v1.after_request
def _attach_rate_limit_headers(response):
    headers = getattr(g, "rate_limit_headers", None) or {}
    for k, v in headers.items():
        if k not in response.headers:
            response.headers[k] = v
    return response


@api_v1.errorhandler(RequestEntityTooLarge)
def _handle_413(_err):
    return error_response(413, "PayloadTooLarge", "Uploaded file or request body exceeds size limit.")


@api_v1.errorhandler(Exception)
def _handle_unexpected(err):
    current_app.logger.exception("Unhandled /api/v1 error: %s", err)
    return error_response(500, "InternalServerError", "An unexpected internal error occurred.")


@api_v1.route("/health", methods=["GET"])
def health():
    """Return service health and NLP/parser dependency availability."""
    dependencies = {
        "flask": _is_module_available("flask"),
        "pypdf": _is_module_available("pypdf"),
        "python_docx": _is_module_available("docx"),
        "sentence_transformers": _is_module_available("sentence_transformers"),
    }
    return success_response({
        "service": "ai-resume-analyzer",
        "healthy": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dependencies": dependencies,
    })


@api_v1.route("/openapi.json", methods=["GET"])
def openapi_spec():
    """Serve the OpenAPI 3.0.3 JSON specification."""
    return jsonify(build_openapi_spec()), 200


@api_v1.route("/analyze", methods=["POST"])
def analyze_api():
    """Programmatically analyze an uploaded PDF/DOCX resume or raw JSON text."""
    job_description = ""
    resume_text = ""

    content_type = (request.content_type or "").lower()

    if "multipart/form-data" in content_type or request.files:
        if "resume" not in request.files:
            return error_response(400, "BadRequest", "Missing 'resume' file field in multipart form data.")

        uploaded = request.files["resume"]
        if not uploaded or not uploaded.filename:
            return error_response(400, "BadRequest", "No resume file selected.")

        extension = os.path.splitext(uploaded.filename)[1].lower()
        if extension not in ALLOWED_EXTENSIONS:
            return error_response(
                415,
                "UnsupportedMediaType",
                "Only PDF (.pdf) and DOCX (.docx) resume files are supported.",
            )

        safe_name = secure_filename(uploaded.filename)
        if not safe_name:
            return error_response(400, "BadRequest", "Invalid resume filename.")

        upload_dir = current_app.config.get("UPLOAD_FOLDER", "uploads")
        os.makedirs(upload_dir, exist_ok=True)
        filepath = os.path.join(upload_dir, f"{uuid.uuid4().hex}_{safe_name}")

        try:
            uploaded.save(filepath)
            resume_text = extract_resume_text(filepath)
        except (DocxReadError, UnsupportedFileFormatError) as exc:
            return error_response(400, "InvalidDocument", str(exc))
        except Exception:
            return error_response(
                400,
                "InvalidDocument",
                f"Unable to extract readable text from the uploaded {extension[1:].upper()} file.",
            )
        finally:
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except OSError:
                    pass

        job_description = request.form.get("job_description", "")

    elif request.is_json:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return error_response(400, "BadRequest", "Request body must be a valid JSON object.")

        raw_resume = payload.get("resume_text")
        if not isinstance(raw_resume, str) or not raw_resume.strip():
            return error_response(400, "BadRequest", "'resume_text' must be a non-empty string.")

        if len(raw_resume) > MAX_TEXT_INPUT_CHARS:
            return error_response(413, "PayloadTooLarge", f"'resume_text' exceeds maximum length of {MAX_TEXT_INPUT_CHARS} characters.")

        resume_text = raw_resume
        raw_jd = payload.get("job_description", "")
        if raw_jd is not None and not isinstance(raw_jd, str):
            return error_response(400, "BadRequest", "'job_description' must be a string when provided.")
        job_description = raw_jd or ""
    else:
        return error_response(
            415,
            "UnsupportedMediaType",
            "Content-Type must be 'multipart/form-data' (file upload) or 'application/json' (resume_text).",
        )

    if not resume_text or not resume_text.strip():
        return error_response(400, "BadRequest", "No readable text found in the submitted resume.")

    job_description = (job_description or "")[:MAX_JD_CHARS]

    resume_sections = extract_sections(resume_text)
    found_skills = extract_skills(resume_text)
    suggestions = get_suggestions(found_skills)
    score_data = calculate_resume_score(resume_text)
    recommendations = generate_recommendations(resume_text)
    ats_result = analyze_ats(resume_text, found_skills)
    job_match = match_resume_to_job(
        found_skills,
        job_description,
        resume_text=resume_text,
        resume_sections=resume_sections,
    )
    keyword_analysis = analyze_keywords(
        resume_text, job_description, resume_sections,
        requirement_groups=job_match.get("requirement_groups", ()),
    )

    return success_response({
        "score": score_data["score"],
        "breakdown": score_data["breakdown"],
        "skills": found_skills,
        "skill_count": len(found_skills),
        "sections": resume_sections,
        "ats": ats_result,
        "keywords": keyword_analysis,
        "recommendations": recommendations,
        "suggestions": suggestions,
        "job_match": job_match,
    })


@api_v1.route("/match", methods=["POST"])
def match_api():
    """Match provided candidate skills and/or resume text against a target job description."""
    if not request.is_json:
        return error_response(
            415,
            "UnsupportedMediaType",
            "Content-Type must be 'application/json'.",
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return error_response(400, "BadRequest", "Request body must be a valid JSON object.")

    job_description = payload.get("job_description")
    if not isinstance(job_description, str) or not job_description.strip():
        return error_response(400, "BadRequest", "'job_description' must be a non-empty string.")

    if len(job_description) > MAX_JD_CHARS:
        return error_response(413, "PayloadTooLarge", f"'job_description' exceeds maximum length of {MAX_JD_CHARS} characters.")

    skills_input = payload.get("skills")
    resume_text = payload.get("resume_text")

    if skills_input is None and (not isinstance(resume_text, str) or not resume_text.strip()):
        return error_response(
            400,
            "BadRequest",
            "Provide at least one of 'skills' (list of strings) or non-empty 'resume_text'.",
        )

    if skills_input is not None:
        if not isinstance(skills_input, list) or not all(isinstance(s, str) for s in skills_input):
            return error_response(400, "BadRequest", "'skills' must be a list of strings.")

    if resume_text is not None:
        if not isinstance(resume_text, str):
            return error_response(400, "BadRequest", "'resume_text' must be a string.")
        if len(resume_text) > MAX_TEXT_INPUT_CHARS:
            return error_response(413, "PayloadTooLarge", f"'resume_text' exceeds maximum length of {MAX_TEXT_INPUT_CHARS} characters.")

    resume_sections = extract_sections(resume_text) if resume_text else None
    extracted = extract_skills(resume_text) if resume_text else []
    combined_skills: List[str] = list(dict.fromkeys((skills_input or []) + extracted))

    match_result = match_resume_to_job(
        combined_skills,
        job_description,
        resume_text=resume_text,
        resume_sections=resume_sections,
    )

    return success_response(match_result)
