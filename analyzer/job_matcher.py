"""Job description matching module.

Extracts technical requirements and skills from a job description, compares them
with the candidate's resume skills, calculates semantic text and section similarities
using sentence embeddings, and combines keyword matching with semantic analysis.
"""

import logging

from analyzer.jd_parser import (
    PREFERRED_SKILL_WEIGHT,
    REQUIRED_SKILL_WEIGHT,
    parse_job_description,
)
from analyzer.semantic_matcher import calculate_semantic_job_match
from analyzer.skill_taxonomy import are_equivalent, find_domain_matches
from analyzer.skills_extractor import extract_skills, get_skill_dictionary_manager

logger = logging.getLogger(__name__)

# Standard disclaimer stating scores are alignment metrics, not hiring guarantees
HIRING_DISCLAIMER = (
    "This match score indicates content and terminology alignment between your resume and "
    "the job description. It is an analytical indicator and does not represent guaranteed "
    "hiring probability, candidate qualification, or an employment outcome."
)


def _vocabulary():
    categories = get_skill_dictionary_manager().get_categories()
    return {
        term.casefold(): name
        for group in categories.values()
        for name, aliases in group.items()
        for term in (name, *aliases)
    }


# Preserve historical imports. Matching reads the active dictionary on each request.
JOB_SKILLS = get_skill_dictionary_manager().get_skills()
SKILL_ALIASES = {key: name for key, name in _vocabulary().items() if key != name.casefold()}


def extract_job_skills(text):
    return sorted(extract_skills(text), key=str.casefold)


def canonical_job_skill(skill):
    trimmed = skill.strip()
    return _vocabulary().get(trimmed.casefold(), trimmed)


def match_resume_to_job(
    resume_skills, job_description, resume_text=None, resume_sections=None, is_multilingual=False
):
    """Keep explicit coverage separate from the overall keyword and semantic match."""
    parsed = parse_job_description(job_description)
    required = parsed["required_skills"]
    preferred = parsed["preferred_skills"]
    unclear = parsed["unclear_skills"]
    vocabulary = _vocabulary()
    candidates = {
        vocabulary.get(s.strip().casefold(), s.strip()) for s in resume_skills or [] if s.strip()
    }
    matched = {
        skill
        for skill in parsed["all_skills"]
        if any(are_equivalent(skill, candidate) for candidate in candidates)
    }
    matching_required = [s for s in required if s in matched]
    missing_required = [s for s in required if s not in matched]
    coverage = round(100 * len(matching_required) / len(required)) if required else None

    # Unlabelled descriptions can still provide overall overlap, never required gaps.
    weights = {s: REQUIRED_SKILL_WEIGHT for s in required}
    weights.update({s: PREFERRED_SKILL_WEIGHT for s in preferred})
    if not weights:
        weights = dict.fromkeys(unclear, 1)
    matching = [s for s in weights if s in matched]
    missing = [s for s in weights if s not in matched]
    semantic = {}
    if weights:
        try:
            semantic = calculate_semantic_job_match(
                resume_text=resume_text,
                job_description=job_description,
                resume_sections=resume_sections,
                resume_skills=sorted(candidates),
                missing_skills=missing,
                **({"prefer_multilingual": True} if is_multilingual else {}),
            )
        except Exception as exc:
            logger.warning("Semantic matching failed (%s)", type(exc).__name__)
            semantic = {"status": "error"}

    related = {
        item["required_skill"]: item
        for item in semantic.get("semantically_related_skills") or []
        if item["required_skill"] in missing
    }
    similarity = semantic.get("semantic_similarity")
    credit = sum(weights[s] for s in matching)
    credit += sum(weights[s] * item.get("similarity", 60) / 100 for s, item in related.items())
    keyword = round(100 * credit / sum(weights.values())) if weights else 0
    overall = keyword
    has_description = bool((job_description or "").strip())
    if not has_description:
        explanation = "No job description was provided for comparison."
    elif not parsed["all_skills"]:
        explanation = "No recognizable technical skills were detected in the provided job description."
    elif not weights:
        explanation = "Only optional skills were identified."
    elif resume_text is not None and similarity is not None:
        overall = round((keyword + similarity) / 2)
        explanation = (
            f"Overall match score ({overall}%) combines keyword matching ({keyword}%) "
            f"and semantic content similarity ({similarity}%)."
        )
    elif preferred:
        explanation = (
            f"Weighted skill match is {keyword}%. Required skills carry twice the preferred weight."
        )
    else:
        explanation = f"Skill overlap is {keyword}%."
    if coverage is None:
        explanation += " Required-skill coverage is unavailable."
    else:
        explanation += (
            f" {len(matching_required)} of {len(required)} required skills were exact matches."
        )
    if semantic.get("status") == "error":
        explanation += " Semantic matching is unavailable. This result uses keyword-only matching."

    return {
        "has_job_description": has_description,
        "required_skills": required,
        "preferred_skills": preferred,
        "optional_skills": parsed["optional_skills"],
        "unclear_skills": unclear,
        "required_skill_coverage": coverage,
        "must_have_skills": required,
        "nice_to_have_skills": preferred,
        "matching_required_skills": matching_required,
        "missing_required_skills": missing_required,
        "matching_preferred_skills": [s for s in preferred if s in matched],
        "missing_preferred_skills": [s for s in preferred if s not in matched],
        "matched_mentions": sorted(matched, key=str.casefold),
        "matching_skills": matching,
        "exact_matching_skills": matching,
        "semantically_related_skills": list(related.values()),
        "domain_related_skills": find_domain_matches(candidates, missing),
        "missing_skills": [s for s in missing_required if s not in related],
        "jd_details": {
            key: parsed[key]
            for key in ("min_experience_years", "education_requirements", "seniority_level")
        },
        "match_percentage": overall,
        "keyword_match_percentage": keyword,
        "semantic_match_percentage": similarity,
        "section_similarities": semantic.get("section_similarities") or {},
        "total_required": len(required),
        "total_matching": len(matching_required) + len(set(required).intersection(related)),
        "exact_matching_count": len(matching_required),
        "semantic_matching_count": len(set(required).intersection(related)),
        "explanation": f"{explanation} {HIRING_DISCLAIMER}",
        "disclaimer": HIRING_DISCLAIMER,
        "semantic_status": semantic.get("status", "unavailable"),
    }
