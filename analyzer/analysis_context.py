"""Per-upload inputs, shared analyzer results and response projections."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from analyzer.analyzer_runner import AnalyzerRunner


@dataclass
class AnalysisContext:
    original_text: str
    normalized_text: str
    sections: dict | None
    links: dict
    skills: list[str] | None
    job_description: str
    target_role: str | None
    runner: AnalyzerRunner
    section_evidence: dict | None
    score_data: dict
    results: dict = field(default_factory=dict)
    keyword_analysis: dict | None = None
    ats_result: dict | None = None
    multi_role_match: dict | None = None
    anonymized: dict | None = None

    @property
    def skill_count(self):
        return len(self.skills) if self.skills is not None else None

    def snapshot(self):
        if self.results["readability"] is None or self.skills is None:
            return None
        return {
            "text": self.original_text[:12000],
            "score": self.score_data["score"],
            "breakdown": self.score_data["breakdown"],
            "skills": self.skills,
            "readability": self.results["readability"],
            "word_count": len(self.original_text.split()),
        }

    def report(self):
        return {
            **self.results,
            "analyzer_status": self.runner.status,
            "warnings": self.runner.warnings,
            "score": self.score_data["score"],
            "breakdown": self.score_data["breakdown"],
            "skills": self.skills,
        }

    def api_payload(self, roadmap_id=None):
        report = self.report()
        payload = report.copy()
        payload["score_breakdown"] = payload.pop("breakdown")
        return {
            **payload,
            "status": "partial" if self.runner.warnings else "success",
            "skill_count": self.skill_count,
            "ats_result": self.ats_result,
            "keyword_analysis": self.keyword_analysis,
            "multi_role_match": self.multi_role_match,
            "roadmap_id": roadmap_id,
            "resume_sections": self.sections,
            "extracted_links": self.links,
            "section_evidence": self.section_evidence,
            "report": report,
        }

    def template_data(self, roadmap_id=None):
        score = self.score_data["score"]
        return {
            **self.results,
            "warnings": self.runner.warnings,
            "job_description": self.job_description,
            "found_skills": self.skills,
            "skill_count": self.skill_count,
            "resume_text": self.original_text,
            "resume_score": score,
            "score_breakdown": self.score_data["breakdown"],
            "category_details": self.score_data.get("category_details", {}),
            "overall_explanation": self.score_data.get("overall_explanation", ""),
            "scoring_formula": self.score_data.get("scoring_formula", ""),
            "improvement_areas": self.score_data.get("improvement_areas", []),
            "keyword_analysis": self.keyword_analysis,
            "ats_result": self.ats_result,
            "multilingual_analysis": self.results["multilingual"],
            "action_verb_analysis": self.results["action_verbs"],
            "readability_analysis": self.results["readability"],
            "timeline_analysis": self.results["timeline"],
            "resume_sections": self.sections,
            "section_evidence": self.section_evidence,
            "selected_role": self.target_role,
            "roadmap_id": roadmap_id,
            "anonymized": self.anonymized,
            "blind_report_json": json.dumps(
                {
                    "score": score,
                    "skills": self.skills,
                    "anonymized": self.anonymized,
                }
            ),
            "multi_role_match": self.multi_role_match,
            "multi_role_report_json": json.dumps(
                {
                    "score": score,
                    "multi_role_match": self.multi_role_match,
                }
            ),
            "extracted_links": self.links,
            "report_json": json.dumps(self.report()),
        }
