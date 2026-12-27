"""Stateless previews of edits to the sections of one analyzed resume."""

import unicodedata

from analyzer.job_matcher import match_resume_to_job
from analyzer.multilingual import normalize_multilingual_resume
from analyzer.resume_scorer import calculate_resume_score
from analyzer.section_detector import (
    STANDARD_SECTIONS,
    extract_sections,
    normalize_heading,
)
from analyzer.skills_extractor import extract_skills

LABELS = {"header": "Header", **dict(STANDARD_SECTIONS)}
MAX_EDIT_LENGTH = 12000
MAX_TOTAL_LENGTH = 40000


class InvalidEdit(ValueError):
    pass


def snapshot(text, links, job, score, match):
    return {
        "text": text,
        "links": {key: links.get(key, []) for key in ("emails", "phone_numbers")},
        "job": job,
        "original": {
            "score": score["score"],
            "breakdown": score["breakdown"],
            "match": match.get("match_percentage") if job.strip() else None,
        },
    }


def _key(line):
    return " ".join(unicodedata.normalize("NFKC", line).casefold().split())


def _compose(text, edits):
    blocks = [("header", "", [])]
    retained = set()
    for line in text.splitlines():
        heading = normalize_heading(line)
        if heading:
            blocks.append((heading, line, []))
        else:
            blocks[-1][2].append(line)
            if blocks[-1][0] not in edits:
                retained.add(_key(line))

    present = {key for key, _, _ in blocks}
    blocks.extend(
        (key, LABELS[key], []) for key in LABELS if key in edits and key not in present
    )
    output = []
    applied = set()
    for key, title, lines in blocks:
        if key in edits:
            if key in applied:
                continue
            applied.add(key)
            lines = []
            for line in edits[key].splitlines():
                normalized = _key(line)
                if normalized and normalized not in retained:
                    retained.add(normalized)
                    lines.append(line.strip())
            if not lines:
                continue
        if title:
            output.append(title)
        output.extend(lines)
    return "\n".join(output)


def simulate(baseline, edits):
    if not isinstance(edits, dict) or not edits.keys() <= LABELS.keys():
        raise InvalidEdit("Choose valid resume sections.")
    sections = extract_sections(baseline["text"])
    changes = {}
    total = 0
    for key, value in edits.items():
        if not isinstance(value, str) or len(value) > MAX_EDIT_LENGTH:
            raise InvalidEdit("Use up to 12,000 characters per section.")
        if any(
            unicodedata.category(c) in {"Cc", "Cs"} and c not in "\r\n\t" for c in value
        ):
            raise InvalidEdit("Remove unsupported control characters.")
        total += len(value)
        if total > MAX_TOTAL_LENGTH:
            raise InvalidEdit("Use up to 40,000 characters across edits.")
        if value.strip() != sections.get(key, "").strip():
            if any(normalize_heading(line) for line in value.splitlines()):
                raise InvalidEdit(
                    "Enter content only. Choose section headings from the menu."
                )
            changes[key] = value

    original = baseline["original"]
    if not changes:
        return {"original": original, "preview": original, "priorities": []}

    def evaluate(selected):
        text = _compose(baseline["text"], selected)
        return text, calculate_resume_score(text, extracted_links=baseline["links"])

    text, result = evaluate(changes)
    match = None
    if baseline["job"].strip():
        language = normalize_multilingual_resume(text)
        multilingual = language["language"]["is_multilingual"]
        match = match_resume_to_job(
            extract_skills(text),
            baseline["job"],
            resume_text=language["normalized_text"] if multilingual else text,
            resume_sections=extract_sections(text),
            is_multilingual=multilingual,
        )["match_percentage"]

    priorities = []
    for key in changes:
        others = {k: v for k, v in changes.items() if k != key}
        without = evaluate(others)[1]["score"] if others else original["score"]
        priorities.append({"section": LABELS[key], "points": result["score"] - without})
    return {
        "original": original,
        "preview": {
            "score": result["score"],
            "breakdown": result["breakdown"],
            "match": match,
        },
        "priorities": sorted(priorities, key=lambda item: -item["points"]),
    }
