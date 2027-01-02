"""Job description matching module.

Extracts technical requirements and skills from a job description, compares them
with the candidate's resume skills, calculates semantic text and section similarities
using sentence embeddings, and combines keyword matching with semantic analysis.
"""

import logging
import re
from typing import Dict, List, Optional, Set, Tuple

from analyzer.requirement_groups import choice_alias_patterns, evaluate_groups
from analyzer.semantic_matcher import (
    DEFAULT_SEMANTIC_THRESHOLD,
    calculate_semantic_job_match,
    identify_semantically_related_skills,
)
from analyzer.skill_taxonomy import (
    SKILL_GRAPH,
    are_equivalent,
    expand_related_skills,
    find_domain_matches,
    normalize_skill,
)
from analyzer.skill_dictionary import _compile_term
from analyzer.skill_context import classify_skills, mask_unsupported
from analyzer.skills_extractor import extract_skill_context, get_skill_dictionary_manager

logger = logging.getLogger(__name__)

# Standard disclaimer stating scores are alignment metrics, not hiring guarantees
HIRING_DISCLAIMER = (
    "This match score indicates content and terminology alignment between your resume and "
    "the job description. It is an analytical indicator and does not represent guaranteed "
    "hiring probability, candidate qualification, or an employment outcome."
)

# Pre-defined list of skills and technical requirements.
# Reuses the core skills from skills_extractor and expands with standard tools/technologies.
JOB_SKILLS = [
    # Programming Languages
    "Python", "Java", "C++", "C", "C#", "JavaScript", "TypeScript",
    "Go", "Rust", "PHP", "Ruby", "Swift", "Kotlin", "R", "Scala",
    # Web & Frameworks
    "HTML", "CSS", "React", "Angular", "Vue", "Next.js", "Node.js",
    "Express", "Flask", "Django", "FastAPI", "Spring Boot", "ASP.NET",
    # Databases & Caching
    "SQL", "MySQL", "PostgreSQL", "MongoDB", "Redis", "SQLite",
    "Oracle", "Cassandra", "DynamoDB",
    # Cloud, DevOps & Tools
    "AWS", "Azure", "GCP", "Google Cloud", "Docker", "Kubernetes",
    "Git", "GitHub", "GitLab", "CI/CD", "Linux", "Terraform",
    # AI / ML & Data Science
    "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
    "Data Analysis", "Pandas", "NumPy", "TensorFlow", "PyTorch", "Scikit-Learn",
    # Core Engineering & Concepts
    "REST API", "GraphQL", "Data Structures", "Algorithms", "OOP",
    "Microservices", "System Design", "Agile", "Scrum",
    # Soft & Professional Skills
    "Communication", "Problem Solving", "Teamwork", "Leadership"
]

# Aliases mapping variant skill terms to canonical skill names
SKILL_ALIASES: Dict[str, str] = {
    "js": "JavaScript",
    "ts": "TypeScript",
    "py": "Python",
    "react.js": "React",
    "reactjs": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "vue.js": "Vue",
    "vuejs": "Vue",
    "golang": "Go",
    "postgres": "PostgreSQL",
    "mongo": "MongoDB",
    "k8s": "Kubernetes",
    "amazon web services": "AWS",
    "google cloud platform": "GCP",
    "ml": "Machine Learning",
    "dl": "Deep Learning",
    "natural language processing": "NLP",
    "restful api": "REST API",
    "restful apis": "REST API",
    "rest apis": "REST API",
    "rest": "REST API",
    "object oriented programming": "OOP",
    "object-oriented programming": "OOP",
}


# Pre-compile context-aware patterns once for JOB_SKILLS and SKILL_ALIASES
_JOB_SKILL_PATTERNS = [(skill, _compile_term(skill)) for skill in JOB_SKILLS]
_JOB_ALIAS_PATTERNS = [
    (canonical_name, _compile_term(alias))
    for alias, canonical_name in SKILL_ALIASES.items()
]


def extract_job_skills(text: Optional[str]) -> List[str]:
    """Extract unique relevant skills and requirements from a job description text.

    Args:
        text: Raw text of the job description.

    Returns:
        Sorted list of unique detected canonical skills.
    """
    if not text or not text.strip():
        return []

    found: Set[str] = set()

    # 1. Match canonical skills using context-aware boundaries
    for skill, pattern in _JOB_SKILL_PATTERNS:
        if pattern.search(text):
            found.add(skill)

    # 2. Match additional, unambiguous taxonomy aliases
    combined_aliases: Dict[str, str] = {}
    ambiguous_short_aliases = {"cv", "ai", "dl", "tf"}
    for canonical, meta in SKILL_GRAPH.items():
        for alias in meta.get("aliases", []):
            alias_low = alias.lower()
            if (
                alias_low not in combined_aliases
                and alias_low not in SKILL_ALIASES
                and alias_low not in ambiguous_short_aliases
                and len(alias_low) >= 2
            ):
                combined_aliases[alias_low] = canonical

    for alias, canonical_name in combined_aliases.items():
        if _compile_term(alias).search(text):
            found.add(normalize_skill(canonical_name))
    # 3. Match explicit aliases using context-aware boundaries
    for canonical_name, pattern in _JOB_ALIAS_PATTERNS:
        if pattern.search(text):
            found.add(canonical_name)

    return sorted(found, key=lambda s: s.lower())


def canonical_job_skill(skill: str) -> str:
    """Return the canonical job skill name for a resume skill."""
    trimmed = skill.strip()
    canonical = normalize_skill(SKILL_ALIASES.get(trimmed.lower(), trimmed))
    return next(
        (name for name in JOB_SKILLS if are_equivalent(name, canonical)),
        canonical,
    )


def _job_skill_context(text, has_choices):
    if not has_choices or not text:
        return extract_skill_context(text)
    # Classify all mentions together so a skill name containing a cue
    # (e.g. "Machine Learning") cannot change the status of a nearby claim.
    aliases, trailing = choice_alias_patterns()
    patterns = get_skill_dictionary_manager().get_patterns() + aliases
    # Only use the looser clause-ending pattern if there is no dictionary
    # mention. Incidental wording must not override a known negative claim.
    recognized = {
        name for name, variants in patterns
        if name in trailing and any(pattern.search(text) for pattern in variants)
    }
    patterns.extend((name, [pattern]) for name, pattern in trailing.items()
                    if name not in recognized)
    return classify_skills(text, patterns)


def match_resume_to_job(
    resume_skills: List[str],
    job_description: Optional[str],
    resume_text: Optional[str] = None,
    resume_sections: Optional[Dict[str, str]] = None,
    is_multilingual: bool = False,
) -> Dict:
    """Compare extracted resume skills and content with job description requirements.

    Combines traditional keyword matching with NLP sentence embedding similarity
    across resume text and sections, and identifies semantically related skills.

    Args:
        resume_skills: List of skills detected in the candidate's resume.
        job_description: Plain text job description pasted by the user.
        resume_text: Optional full plain text of the resume for semantic analysis.
        resume_sections: Optional dictionary of detected resume sections.

    Returns:
        Structured dictionary containing:
        - matching_skills: List of skills found directly in both resume and job.
        - semantically_related_skills: List of skills matched via semantic similarity.
        - missing_skills: Individual gaps or one choice per unresolved group.
        - required_skills: Inventory of all recognized skills, including alternatives.
        - requirement_groups: Options, minimum, matched evidence and remaining needs.
        - has_choices: Whether any requirement allows alternative skills.
        - match_percentage: Integer percentage (0-100) combining keyword & semantic match.
        - keyword_match_percentage: Weighted coverage including eligible partial credit.
        - semantic_match_percentage: Integer percentage of semantic similarity or None.
        - section_similarities: Dict mapping section names to similarity percentages.
        - total_required: Sum of the minimum counts across requirements.
        - total_matching: Filled requirements, capped at each group's minimum.
        - has_job_description: Boolean indicating if a non-empty JD was provided.
        - explanation: Transparent explanation of the calculation formula and breakdown.
        - disclaimer: Notice that scores are alignment metrics, not hiring guarantees.
        - semantic_status: 'available', 'unavailable', or 'error'.
    """
    is_empty_jd = not job_description or not job_description.strip()

    if is_empty_jd:
        return {
            "has_choices": False,
            "requirement_groups": [],
            "matching_skills": [],
            "exact_matching_skills": [],
            "semantically_related_skills": [],
            "domain_related_skills": [],
            "missing_skills": [],
            "required_skills": [],
            "must_have_skills": [],
            "nice_to_have_skills": [],
            "matching_required_skills": [],
            "missing_required_skills": [],
            "matching_preferred_skills": [],
            "missing_preferred_skills": [],
            "jd_details": {
                "min_experience_years": None,
                "education_requirements": [],
                "seniority_level": "Unspecified",
            },
            "match_percentage": 0,
            "keyword_match_percentage": 0,
            "semantic_match_percentage": None,
            "section_similarities": {},
            "total_required": 0,
            "total_matching": 0,
            "exact_matching_count": 0,
            "semantic_matching_count": 0,
            "has_job_description": False,
            "explanation": "No job description was provided for comparison.",
            "disclaimer": HIRING_DISCLAIMER,
            "semantic_status": "unavailable",
        }

    # Parse structured JD requirements (Must-Have vs Nice-to-Have, experience, education, seniority)
    from analyzer.jd_parser import (
        PREFERRED_SKILL_WEIGHT,
        REQUIRED_SKILL_WEIGHT,
        parse_job_description,
    )

    parsed_jd = parse_job_description(job_description)
    must_have_skills = parsed_jd["required_skills"]
    nice_to_have_skills = parsed_jd["preferred_skills"]
    required = parsed_jd["all_skills"]
    jd_details = {
        "min_experience_years": parsed_jd["min_experience_years"],
        "education_requirements": parsed_jd["education_requirements"],
        "seniority_level": parsed_jd["seniority_level"],
    }

    # Handle case where no recognizable skills are detected in the job description early
    if not required:
        explanation = (
            "No recognizable technical skills were detected in the provided job description. "
            "Try including specific tools, technologies or languages. "
            f"{HIRING_DISCLAIMER}"
        )

        return {
            "has_choices": False,
            "requirement_groups": [],
            "matching_skills": [],
            "exact_matching_skills": [],
            "semantically_related_skills": [],
            "domain_related_skills": [],
            "must_have_skills": [],
            "nice_to_have_skills": [],
            "matching_required_skills": [],
            "missing_required_skills": [],
            "matching_preferred_skills": [],
            "missing_preferred_skills": [],
            "jd_details": jd_details,
            "missing_skills": [],
            "required_skills": [],
            "match_percentage": 0,
            "keyword_match_percentage": 0,
            "semantic_match_percentage": None,
            "section_similarities": {},
            "total_required": 0,
            "total_matching": 0,
            "exact_matching_count": 0,
            "semantic_matching_count": 0,
            "has_job_description": True,
            "explanation": explanation,
            "disclaimer": HIRING_DISCLAIMER,
            "semantic_status": "unavailable",
        }

    requirements = parsed_jd["requirement_groups"]
    has_choices = any(len(group["options"]) > 1 for group in requirements)
    source = resume_text or "\n".join(
        value for value in (resume_sections or {}).values() if isinstance(value, str)
    )
    context = _job_skill_context(source, has_choices)
    excluded = {
        canonical_job_skill(name).casefold() for name, claim in context.items()
        if claim["status"] != "demonstrated"
    }
    semantic_text = mask_unsupported(resume_text, context)
    semantic_sections = resume_sections
    if resume_sections and any(
        hit["status"] != "demonstrated" for claim in context.values() for hit in claim["evidence"]
    ):
        semantic_sections = {
            key: mask_unsupported(value, _job_skill_context(value, has_choices))
            for key, value in resume_sections.items()
        }

    # Normalize resume skills for case-insensitive and alias-aware comparison
    supplied = {
        canonical_job_skill(skill)
        for skill in (resume_skills or [])
        if skill.strip()
    }

    evidence = {s for s in supplied if s.casefold() not in excluded}
    resume_skills_canonical = sorted(evidence, key=str.casefold)

    # Keyword intersection (exact canonical matches)
    matching: List[str] = []
    initial_missing: List[str] = []

    for req in required:
        if any(are_equivalent(req, cand) for cand in resume_skills_canonical):
            matching.append(req)
        else:
            initial_missing.append(req)
    matching_required = [s for s in must_have_skills if s in matching]
    matching_preferred = [s for s in nice_to_have_skills if s in matching]

    # An unused alternative may still be required by a different group.
    exact = set(matching)
    # A demonstrated skill already receiving direct credit cannot stand in
    # for a second, different skill through semantic similarity.
    available_evidence = evidence - exact
    open_groups = [
        group for group in requirements
        if len(exact.intersection(group["options"])) < group["minimum"]
    ]
    open_options = {name for group in open_groups for name in group["options"]}
    eligible_missing = [
        s for s in initial_missing if s in open_options and s.casefold() not in excluded
    ]
    eligible_targets = set(eligible_missing)
    domain_related_skills = find_domain_matches(resume_skills_canonical, eligible_missing)

    # Perform semantic matching with graceful error handling
    semantic_result = {
        "semantic_similarity": None,
        "section_similarities": {},
        "semantically_related_skills": [],
        "status": "unavailable",
        "error_message": None,
    }

    try:
        semantic_kwargs = {}
        if is_multilingual:
            semantic_kwargs["prefer_multilingual"] = True
        if len(eligible_targets) > 1 or has_choices:
            # The best candidate for two targets may be the same skill.
            semantic_kwargs["all_candidates_for"] = eligible_targets
        semantic_result = calculate_semantic_job_match(
            resume_text=semantic_text,
            job_description=job_description,
            resume_sections=semantic_sections,
            resume_skills=sorted(available_evidence, key=str.casefold),
            missing_skills=eligible_missing,
            **semantic_kwargs,
        )
    except Exception as exc:
        logger.warning("Error running semantic matching: %s", exc)
        semantic_result = {
            "semantic_similarity": None,
            "section_similarities": {},
            "semantically_related_skills": [],
            "status": "error",
            "error_message": str(exc),
        }

    semantically_related = []
    for item in semantic_result.get("semantically_related_skills") or []:
        target = normalize_skill(item.get("required_skill"))
        candidate = normalize_skill(item.get("matched_skill"))
        similarity = item.get("similarity")
        if (target in eligible_targets and candidate in available_evidence
                and isinstance(similarity, (int, float)) and 0 < similarity <= 100):
            semantically_related.append({
                **item, "required_skill": target, "matched_skill": candidate,
            })
    section_similarities = semantic_result.get("section_similarities") or {}
    semantic_sim = semantic_result.get("semantic_similarity")
    semantic_status = semantic_result.get("status", "unavailable")
    semantic_error = semantic_result.get("error_message")
    if semantic_sim is not None and not (
        isinstance(semantic_sim, (int, float)) and 0 <= semantic_sim <= 100
    ):
        semantic_sim = None
        semantic_status = "error"
        semantic_error = "Invalid semantic similarity percentage"

    groups = evaluate_groups(requirements, matching, semantically_related)
    total_required = exact_matching_count = semantic_matching_count = 0
    total_weight = weighted_score = 0.0
    gaps = {"required": [], "preferred": []}
    final_missing = []
    for group in groups:
        weight = REQUIRED_SKILL_WEIGHT if group["level"] == "required" else PREFERRED_SKILL_WEIGHT
        filled = group["minimum"] - group["remaining"]
        total_required += group["minimum"]
        exact_matching_count += filled
        total_weight += group["minimum"] * weight
        partial = sum(item["similarity"] for item in group["related"]) / 100
        weighted_score += (filled + partial) * weight
        # Preserve integer percentages in the response after scoring the raw pairs.
        group["related"] = [
            {**item, "similarity": round(item["similarity"])} for item in group["related"]
        ]
        if group["gap"]:
            gaps[group["level"]].append(group["gap"])
            # Keep existing semantic accounting for single skills. A related
            # skill is not enough to select an option on the applicant's behalf.
            if len(group["options"]) == 1 and group["related"]:
                semantic_matching_count += 1
            else:
                final_missing.append(group["gap"])

    semantically_related = [item for group in groups for item in group["related"]]
    total_matching = exact_matching_count + semantic_matching_count
    missing_required = sorted(gaps["required"], key=str.lower)
    missing_preferred = sorted(gaps["preferred"], key=str.lower)
    final_missing.sort(key=str.lower)
    keyword_percentage = (
        round((weighted_score / total_weight) * 100)
        if total_weight > 0
        else 0
    )

    # Calculate combined match percentage and explanation
    if has_choices:
        match_percentage = keyword_percentage
        explanation_parts = [
            f"{exact_matching_count} of {total_required} skill requirements met directly. "
            f"Weighted keyword match is {keyword_percentage}%. "
            "Each choice counts only up to its requested minimum."
        ]
        if semantically_related:
            explanation_parts.append("Related skills receive partial credit.")
        if resume_text is not None and semantic_sim is not None:
            match_percentage = round(0.5 * keyword_percentage + 0.5 * semantic_sim)
            explanation_parts.append(
                f"Overall match averages keyword coverage and semantic similarity ({semantic_sim}%)."
            )
        elif semantic_status == "error":
            explanation_parts.append("Text similarity was unavailable. Only keyword coverage was used.")
        explanation_parts.append(HIRING_DISCLAIMER)
    elif resume_text is not None and semantic_sim is not None:
        # Both keyword and semantic representations are available
        combined_percentage = round(0.5 * keyword_percentage + 0.5 * semantic_sim)
        match_percentage = combined_percentage

        explanation_parts = [
            f"Overall match score ({match_percentage}%) combines keyword matching ({keyword_percentage}%) "
            f"and semantic content similarity ({semantic_sim}%).",
            f"{exact_matching_count} of {total_required} required skills were exact matches."
        ]

        if semantically_related:
            related_items = [
                f"'{s['matched_skill']}' relates to '{s['required_skill']}' ({s['similarity']}%)"
                for s in semantically_related
            ]
            explanation_parts.append(
                f"Identified {len(semantically_related)} semantically related skill(s): "
                + ", ".join(related_items) + "."
            )

        explanation_parts.append(HIRING_DISCLAIMER)

    else:
        # Fallback to keyword-only matching (e.g. when resume_text was not passed, or model error)
        match_percentage = keyword_percentage

        if nice_to_have_skills:
            explanation_parts = [
                f"Weighted skill match is {keyword_percentage}% "
                f"(Must-Have: {len(matching_required)}/{len(must_have_skills)}, "
                f"Nice-to-Have: {len(matching_preferred)}/{len(nice_to_have_skills)})."
            ]
        elif semantically_related:
            explanation_parts = [
                f"Match percentage measures skill overlap: "
                f"({exact_matching_count} exact + {semantic_matching_count} semantic / {total_required} required) = {keyword_percentage}%."
            ]
        else:
            explanation_parts = [
                f"Match percentage measures skill overlap: "
                f"({total_matching} matching / {total_required} required) × 100 = {keyword_percentage}%."
            ]

        if semantically_related:
            related_items = [
                f"'{s['matched_skill']}' relates to '{s['required_skill']}' ({s['similarity']}%)"
                for s in semantically_related
            ]
            explanation_parts.append(
                f"Identified {len(semantically_related)} semantically related skill(s): "
                + ", ".join(related_items) + "."
            )

        if semantic_status == "error":
            explanation_parts.append(
                f"Note: Semantic NLP analysis encountered an error ({semantic_error}); "
                "reverted to keyword-only matching."
            )

        explanation_parts.append(HIRING_DISCLAIMER)

    if not has_choices and nice_to_have_skills and resume_text is not None and semantic_sim is not None:
        explanation_parts.insert(
            1,
            f"Weighted breakdown prioritizes must-have skills ({len(matching_required)}/{len(must_have_skills)} matched) "
            f"over preferred skills ({len(matching_preferred)}/{len(nice_to_have_skills)} matched)."
        )

    explanation = " ".join(explanation_parts)

    return {
        "requirement_groups": groups,
        "has_choices": has_choices,
        "matching_skills": matching,
        "exact_matching_skills": matching,
        "semantically_related_skills": semantically_related,
        "domain_related_skills": domain_related_skills,
        "missing_skills": final_missing,
        "required_skills": required,
        "must_have_skills": must_have_skills,
        "nice_to_have_skills": nice_to_have_skills,
        "matching_required_skills": matching_required,
        "missing_required_skills": missing_required,
        "matching_preferred_skills": matching_preferred,
        "missing_preferred_skills": missing_preferred,
        "jd_details": jd_details,
        "match_percentage": match_percentage,
        "keyword_match_percentage": keyword_percentage,
        "semantic_match_percentage": semantic_sim,
        "section_similarities": section_similarities,
        "total_required": total_required,
        "total_matching": total_matching,
        "exact_matching_count": exact_matching_count,
        "semantic_matching_count": semantic_matching_count,
        "has_job_description": True,
        "explanation": explanation,
        "disclaimer": HIRING_DISCLAIMER,
        "semantic_status": semantic_status,
    }
