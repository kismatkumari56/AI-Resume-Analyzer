"""Request-scoped analysis context for the shared resume analysis pipeline.

Provides a lightweight, isolated container holding extracted resume artifacts
and intermediate/final analyzer results for a single analysis request.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
import uuid


@dataclass
class AnalysisContext:
    """Isolated, request-scoped state container for one resume analysis run.

    Created fresh at the start of ``run_analysis_pipeline()``, populated
    sequentially as stages execute, and discarded after the response is built.
    Contains no global mutable state and no dependency on Flask request objects.
    """

    # Request metadata & inputs
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    filepath: Optional[str] = None
    original_text: Optional[str] = None
    resume_text: str = ""
    job_description: str = ""
    target_role: Optional[str] = None

    # Core extracted artifacts (computed once and reused across stages)
    extracted_links: Optional[Dict[str, Any]] = None
    contact_info: Optional[Dict[str, Any]] = None
    resume_sections: Optional[Dict[str, str]] = None
    present_headings: Optional[Set[str]] = None
    skills: List[str] = field(default_factory=list)
    technical_skills: Optional[List[str]] = None

    # Analyzer outputs (explicitly None until populated)
    certifications: Optional[List[str]] = None
    achievements: Optional[List[str]] = None
    suggestions: Optional[List[str]] = None
    score_data: Optional[Dict[str, Any]] = None
    resume_score: Optional[int] = None
    score_breakdown: Optional[Dict[str, int]] = None
    recommendations: Optional[List[Dict[str, Any]]] = None
    keyword_analysis: Optional[Dict[str, Any]] = None
    ats_result: Optional[Dict[str, Any]] = None
    section_quality: Optional[Dict[str, Any]] = None
    project_analysis: Optional[Dict[str, Any]] = None
    action_verb_analysis: Optional[Dict[str, Any]] = None
    readability_analysis: Optional[Dict[str, Any]] = None
    timeline_analysis: Optional[Dict[str, Any]] = None
    job_match: Optional[Dict[str, Any]] = None
    duplicate_analysis: Optional[Dict[str, Any]] = None
    skill_gap: Optional[Dict[str, Any]] = None
    roadmap: Optional[Dict[str, Any]] = None
    report: Optional[Dict[str, Any]] = None

    # Non-fatal optional stage diagnostics
    stage_errors: Dict[str, str] = field(default_factory=dict)
