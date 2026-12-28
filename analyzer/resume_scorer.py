"""Backward-compatible scoring entry point."""

from typing import Any, Dict, List, Optional

from analyzer.scoring_engine import evaluate, formulas, profile_snapshot, summary
from analyzer.skills_extractor import get_skill_dictionary_manager

_DEFAULT = profile_snapshot()
CATEGORY_MAX_SCORES = dict(_DEFAULT["weights"])
CATEGORY_FORMULAS = formulas(_DEFAULT)
SCORING_FORMULA_SUMMARY = summary(_DEFAULT)


def calculate_resume_score(
    text: Optional[str],
    extracted_links: Optional[Dict[str, Any]] = None,
    skills: Optional[List[str]] = None,
    resume_sections: Optional[Dict[str, str]] = None,
    *,
    include_spans: bool = False,
    skill_context: Optional[Dict[str, Any]] = None,
    profile_key: str = "default",
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Evaluate a resume with a named profile from the installed or supplied config.

    Reuses precomputed ``skills`` from the shared pipeline when ``skill_context``
    is omitted so full-text skill extraction is not repeated unnecessarily.
    """
    if skill_context is None and skills is not None:
        skill_context = {
            skill: {"status": "demonstrated", "evidence": []}
            for skill in dict.fromkeys(s for s in skills if s)
        }
    return evaluate(
        text,
        profile_snapshot(profile_key, config),
        extracted_links,
        skill_context,
        include_spans,
    )
