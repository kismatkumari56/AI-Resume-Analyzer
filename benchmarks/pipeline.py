"""Run python -m benchmarks.pipeline. To compare revisions, run this same
file from each checkout with python -c "exec(open(r'PATH_TO_SCRIPT').read())".
Uses one warmup and five measured DOCX requests with the offline NLP backend.
Call counts are collected in a separate request to exclude instrumentation costs.

Sample run on Windows, Python 3.12, with unused PDF imports stubbed:
Revision             Five stage calls    Full source skill scans    Median ms
e5b4da8 (#146)             10                       6                 102.67
01efbf0 (#147)              5                       4                 111.26
Central pipeline (#148)     5                       1                 104.85

All runs scored 26 and returned Python, Flask and SQL. Stage calls count only
the five named entry points. Scans count all matching dictionary calls on the
original text, excluding section and redaction checks on other inputs.
The short sample demonstrates work reduction, not a reliable latency change.
"""

import io
import os
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from docx import Document


def benchmark():
    os.environ["NLP_MODEL"] = "fallback"
    os.environ["HF_HUB_OFFLINE"] = "1"
    import app
    from analyzer.skills_extractor import get_skill_dictionary_manager

    if hasattr(app, "analyze_resume"):
        from analyzer import analysis_pipeline as stages
    else:
        stages = app

    document = Document()
    for line in (
        "Jane Doe",
        "jane@example.com",
        "Skills",
        "Python, SQL, Flask",
        "Experience",
        "Built APIs for 100 customers using Flask.",
    ):
        document.add_paragraph(line)
    buf = io.BytesIO()
    document.save(buf)
    raw = "".join(p.text + "\n" for p in document.paragraphs)

    with TemporaryDirectory() as folder, ExitStack() as stack:
        stack.enter_context(patch.dict(app.app.config, ROADMAP_DATABASE=Path(folder) / "plans.db"))
        client = app.app.test_client()

        def request():
            with redirect_stdout(io.StringIO()):
                response = client.post(
                    "/api/analyze", data={"resume": (io.BytesIO(buf.getvalue()), "resume.docx")}
                )
            payload = response.get_json()
            assert response.status_code == 200 and payload["status"] == "success", payload.get(
                "warnings"
            )
            return payload["score"], payload["skills"]

        expected = request()
        timings = []
        for _ in range(5):
            start = perf_counter()
            result = request()
            timings.append(1000 * (perf_counter() - start))
            assert result == expected

        def spy(module, name):
            return stack.enter_context(patch.object(module, name, wraps=getattr(module, name)))

        calls = {
            name: spy(stages, name)
            for name in (
                "extract_skills",
                "calculate_resume_score",
                "generate_recommendations",
                "analyze_keywords",
                "analyze_ats",
            )
        }
        scans = spy(get_skill_dictionary_manager(), "extract_skills")
        assert request() == expected
        print("Median request (ms)", round(median(timings), 2))
        print("Score and skills", expected)
        print("Stage calls", {name: call.call_count for name, call in calls.items()})
        print("Full original-text skill scans", sum(c.args[0] == raw for c in scans.call_args_list))


if __name__ == "__main__":
    benchmark()
