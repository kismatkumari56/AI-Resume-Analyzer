"""Versioned JSON Analysis Schema & CLI Batch Analyzer (Issue #207).

Provides a stable, versioned JSON output schema and a terminal CLI mode
(`python -m analyzer.cli_runner <resume_path> --format json|md`) to analyze
single or multiple resumes without starting the Flask server.
"""

import argparse
from datetime import datetime, timezone
import json
import os
import sys
from typing import Any, Dict, List, Optional

from analyzer.ats_checker import analyze_ats
from analyzer.job_matcher import match_resume_to_job
from analyzer.resume_extractor import UnsupportedFileFormatError, extract_resume_text
from analyzer.resume_scorer import calculate_resume_score
from analyzer.section_detector import get_detected_sections
from analyzer.skills_extractor import extract_skills
from analyzer.suggestions import generate_recommendations

SCHEMA_VERSION = "1.0.0"
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def read_resume_file(filepath: str) -> str:
    """Read resume text from a supported file (.pdf, .docx, .txt, .md)."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Resume file not found: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    if ext in {".txt", ".md"}:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    if ext in {".pdf", ".docx"}:
        return extract_resume_text(filepath)

    raise UnsupportedFileFormatError(
        f"Unsupported file format '{ext}'. Supported formats: .pdf, .docx, .txt, .md"
    )


def build_analysis_payload(
    text: str,
    source_path: Optional[str] = None,
    job_description: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a versioned JSON-serializable analysis payload from resume text."""
    score_result = calculate_resume_score(text or "")
    skills = extract_skills(text or "")
    ats_result = analyze_ats(text or "", found_skills=skills)
    detected_sections = get_detected_sections(text or "")
    recommendations = generate_recommendations(text or "")
    job_match = (
        match_resume_to_job(skills, job_description, resume_text=text)
        if job_description and job_description.strip()
        else None
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": source_path,
            "filename": os.path.basename(source_path) if source_path else None,
            "word_count": score_result.get("word_count", 0),
        },
        "summary": {
            "overall_score": score_result.get("score", 0),
            "ats_score": ats_result.get("score", 0),
            "ats_rating": ats_result.get("rating", ""),
            "skills_count": len(skills),
            "sections_detected": detected_sections,
        },
        "score_breakdown": score_result.get("breakdown", {}),
        "skills": skills,
        "ats": ats_result,
        "recommendations": recommendations,
        "job_match": job_match,
    }


def analyze_resume_file(
    filepath: str,
    job_description: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract text from a resume file and return the versioned analysis payload."""
    text = read_resume_file(filepath)
    return build_analysis_payload(text, source_path=filepath, job_description=job_description)


def _expand_input_paths(paths: List[str]) -> List[str]:
    """Expand file and directory paths into a sorted list of candidate resume files."""
    collected: List[str] = []
    for path in paths:
        if os.path.isdir(path):
            for entry in sorted(os.listdir(path)):
                full_path = os.path.join(path, entry)
                if os.path.isfile(full_path) and os.path.splitext(entry)[1].lower() in SUPPORTED_EXTENSIONS:
                    collected.append(full_path)
        else:
            collected.append(path)
    return collected


def analyze_batch(
    paths: List[str],
    job_description: Optional[str] = None,
) -> Dict[str, Any]:
    """Analyze multiple resume files (or directories) under a versioned batch envelope."""
    expanded = _expand_input_paths(paths)
    results: List[Dict[str, Any]] = []
    succeeded = 0
    failed = 0

    for filepath in expanded:
        try:
            payload = analyze_resume_file(filepath, job_description=job_description)
            results.append({"status": "ok", "analysis": payload})
            succeeded += 1
        except Exception as exc:
            results.append({
                "status": "error",
                "source": {"path": filepath, "filename": os.path.basename(filepath)},
                "error": str(exc),
            })
            failed += 1

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_files": len(expanded),
        "succeeded": succeeded,
        "failed": failed,
        "results": results,
    }


def format_as_markdown(payload: Dict[str, Any]) -> str:
    """Render a single versioned analysis payload as a Markdown report."""
    source = payload.get("source") or {}
    summary = payload.get("summary") or {}
    breakdown = payload.get("score_breakdown") or {}
    skills = payload.get("skills") or []
    recommendations = payload.get("recommendations") or []
    job_match = payload.get("job_match")

    title = source.get("filename") or "Resume"
    lines = [
        f"# Resume Analysis: {title}",
        "",
        f"- **Schema Version:** `{payload.get('schema_version', SCHEMA_VERSION)}`",
        f"- **Overall Score:** {summary.get('overall_score', 0)} / 100",
        f"- **ATS Score:** {summary.get('ats_score', 0)} / 100 ({summary.get('ats_rating', 'N/A')})",
        f"- **Word Count:** {source.get('word_count', 0)}",
        f"- **Sections Detected:** {', '.join(summary.get('sections_detected') or []) or 'None'}",
        "",
        "## Score Breakdown",
        "| Category | Score |",
        "| --- | ---: |",
    ]
    for category, value in breakdown.items():
        lines.append(f"| {category} | {value} |")

    lines.extend([
        "",
        "## Detected Skills",
        ", ".join(skills) if skills else "No matching skills detected.",
        "",
        "## Recommendations",
    ])
    if recommendations:
        for rec in recommendations:
            if isinstance(rec, dict):
                lines.append(f"- {rec.get('tip', '')}")
            else:
                lines.append(f"- {rec}")
    else:
        lines.append("- No additional recommendations.")

    if job_match:
        lines.extend([
            "",
            "## Job Match",
            f"- **Match Percentage:** {job_match.get('match_percentage', 0)}%",
            f"- **Matched Skills:** {', '.join(job_match.get('matching_skills') or []) or 'None'}",
            f"- **Missing Skills:** {', '.join(job_match.get('missing_skills') or []) or 'None'}",
        ])

    return "\n".join(lines) + "\n"


def format_batch_markdown(batch_payload: Dict[str, Any]) -> str:
    """Render a batch analysis envelope as a combined Markdown report."""
    lines = [
        "# Batch Resume Analysis",
        "",
        f"- **Schema Version:** `{batch_payload.get('schema_version', SCHEMA_VERSION)}`",
        f"- **Total Files:** {batch_payload.get('total_files', 0)}",
        f"- **Succeeded:** {batch_payload.get('succeeded', 0)}",
        f"- **Failed:** {batch_payload.get('failed', 0)}",
        "",
    ]
    for item in batch_payload.get("results", []):
        if item.get("status") == "ok":
            lines.append(format_as_markdown(item["analysis"]))
        else:
            src = (item.get("source") or {}).get("path", "unknown")
            lines.append(f"## Error: {src}\n- {item.get('error', 'Unknown error')}\n")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m analyzer.cli_runner",
        description="Analyze one or more resumes from the CLI and output versioned JSON or Markdown.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Path(s) to resume files (.pdf, .docx, .txt, .md) or directories for batch mode.",
    )
    parser.add_argument(
        "--format",
        choices=["json", "md"],
        default="json",
        dest="output_format",
        help="Output format: json (default) or md.",
    )
    parser.add_argument(
        "--jd",
        dest="jd_path",
        default=None,
        help="Optional path to a job description text file for job matching.",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        default=None,
        help="Optional file path to write the output instead of stdout.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for `python -m analyzer.cli_runner`."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    job_description: Optional[str] = None
    if args.jd_path:
        if not os.path.exists(args.jd_path):
            print(f"Error: Job description file not found: {args.jd_path}", file=sys.stderr)
            return 1
        with open(args.jd_path, "r", encoding="utf-8") as f:
            job_description = f.read()

    expanded = _expand_input_paths(args.paths)
    if not expanded:
        print("Error: No supported resume files found.", file=sys.stderr)
        return 1

    is_batch = len(expanded) > 1 or os.path.isdir(args.paths[0])
    if is_batch:
        payload = analyze_batch(expanded, job_description=job_description)
        rendered = (
            json.dumps(payload, indent=2)
            if args.output_format == "json"
            else format_batch_markdown(payload)
        )
        exit_code = 0 if payload["failed"] == 0 else 1
    else:
        try:
            payload = analyze_resume_file(expanded[0], job_description=job_description)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        rendered = (
            json.dumps(payload, indent=2)
            if args.output_format == "json"
            else format_as_markdown(payload)
        )
        exit_code = 0

    if args.output_path:
        with open(args.output_path, "w", encoding="utf-8") as f:
            f.write(rendered)
    else:
        print(rendered)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
