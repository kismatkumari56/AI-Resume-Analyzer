"""Analyze each resume with the existing scoring and job matching rules."""

from analyzer.duplicate_detector import detect_duplicates
from analyzer.job_matcher import canonical_job_skill, match_resume_to_job
from analyzer.link_extractor import extract_resume_links
from analyzer.resume_extractor import extract_resume_structured
from analyzer.resume_scorer import calculate_resume_score
from analyzer.section_detector import extract_sections
from analyzer.skills_extractor import (
    extract_skills,
    get_skill_dictionary_manager,
)


def _location_label(location):
    if "page" in location:
        return f"PDF page {location['page']}"
    parts = [
        f"{key.title()} {location[key]}"
        for key in ("header", "table", "row", "cell", "paragraph")
        if key in location
    ]
    return "DOCX " + ", ".join(parts)


def analyze_version(filepath, job_description, version):
    """Analyze one version and resolve findings to excerpts."""
    extraction = extract_resume_structured(filepath)
    text = extraction.text
    if not text.strip():
        return None

    links = extract_resume_links(
        filepath, resume_text=text, fail_silently=True
    )
    skills = extract_skills(text)
    score = calculate_resume_score(
        text, extracted_links=links, include_spans=True
    )
    job_match = match_resume_to_job(
        skills,
        job_description,
        resume_text=text,
        resume_sections=extract_sections(text),
    )
    excerpts = {}

    def evidence(start, end, whole_line=True):
        targets = []
        for block in extraction.blocks:
            if block.start >= end:
                break
            if block.end <= start:
                continue
            left = max(start, block.start) - block.start
            right = min(end, block.end) - block.start
            if whole_line:
                left = block.text.rfind("\n", 0, left) + 1
                line_end = block.text.find("\n", right)
                right = len(block.text) if line_end < 0 else line_end
            # The version prefix keeps anchors unique across both resumes.
            anchor = f"{version}-{block.id}-{left}-{right}"
            label = _location_label(block.location)
            excerpts[anchor] = {
                "location": label,
                "text": block.text[left:right],
            }
            targets.append({"id": anchor, "location": label})
        return targets

    patterns = dict(get_skill_dictionary_manager().get_patterns())
    skill_evidence = {}
    for skill in skills:
        matches = (
            match
            for pattern in patterns.get(skill, ())
            if (match := pattern.search(text))
        )
        first = min(matches, key=lambda match: match.start(), default=None)
        skill_evidence[skill] = evidence(*first.span()) if first else []

    deductions = []
    for category, detail in score["category_details"].items():
        if detail["score"] == detail["max"]:
            continue
        targets = [
            target
            for start, end in detail.get("text_spans", ())
            for target in evidence(start, end)
        ]
        if category == "Technical Skills":
            targets.extend(
                target
                for skill in score["detected_skills"]
                for target in skill_evidence.get(skill, ())
            )
        deductions.append(
            {
                "category": category,
                "explanation": detail["explanation"],
                "improvement": detail["improvement"],
                "evidence": list(
                    {target["id"]: target for target in targets}.values()
                ),
            }
        )

    duplicates = detect_duplicates(text, include_spans=True)["duplicate_pairs"]
    for pair in duplicates:
        pair["first_evidence"] = evidence(*pair["span_1"], whole_line=False)
        pair["second_evidence"] = evidence(*pair["span_2"], whole_line=False)

    source_skills = {
        canonical_job_skill(skill).casefold(): skill for skill in skills
    }
    matches = {
        skill: source_skills[skill.casefold()]
        for skill in job_match["matching_skills"]
    }
    matches.update(
        {
            item["required_skill"]: source_skills.get(
                item["matched_skill"].casefold(), item["matched_skill"]
            )
            for item in job_match["semantically_related_skills"]
        }
    )
    return {
        "score": score,
        "job_match": job_match,
        "matches": matches,
        "skills": skill_evidence,
        "deductions": deductions,
        "duplicates": duplicates,
        "excerpts": excerpts,
    }


def compare_versions(before, after):
    """Compare score totals and covered job skills."""
    before_matches = before["matches"].keys()
    after_matches = after["matches"].keys()
    before_scores = before["score"]["breakdown"]
    after_scores = after["score"]["breakdown"]
    return {
        "score_delta": after["score"]["score"] - before["score"]["score"],
        "category_deltas": {
            category: after_scores[category] - points
            for category, points in before_scores.items()
        },
        "gained": sorted(after_matches - before_matches, key=str.casefold),
        "lost": sorted(before_matches - after_matches, key=str.casefold),
        "remaining": after["job_match"]["missing_skills"],
    }
