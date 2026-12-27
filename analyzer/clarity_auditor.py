"""Resume Buzzword, Cliché & Passive Voice Clarity Auditor (Issue #190).

Detects vague cliché buzzwords, passive-voice or weak-ownership constructions,
and overly long sentences, returning line-level suggestions with stronger active
alternatives and a 0-100 clarity score without mutating original resume text.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_MAX_SENTENCE_WORDS = 30

CLICHE_BUZZWORDS: Dict[str, str] = {
    "hardworking": "Demonstrate diligence with quantified output (e.g., 'Delivered 12 sprint features with zero missed deadlines').",
    "team player": "Show collaboration directly (e.g., 'Partnered with 4 engineers and product leads to ship [feature]').",
    "synergy": "Specify the concrete cross-team integration or workflow efficiency achieved.",
    "go-getter": "Replace with proactive ownership verb (e.g., 'Initiated', 'Spearheaded', 'Launched').",
    "self-starter": "Show autonomous execution (e.g., 'Independently architected and shipped [project]').",
    "results-driven": "Lead with the actual measurable result (e.g., 'Increased API throughput by 35%').",
    "detail-oriented": "Prove precision through quality metrics (e.g., 'Reduced production defects by 40% via automated tests').",
    "think outside the box": "Describe the specific creative solution or architectural approach you introduced.",
    "fast learner": "Cite rapid onboarding or new-stack delivery (e.g., 'Adopted Go and shipped production service within 3 weeks').",
    "proven track record": "Quantify your history directly (e.g., '3+ years delivering production ML pipelines').",
    "value add": "Name the measurable business or user value created.",
    "best of breed": "Describe the specific technical standard or benchmark achieved.",
    "rockstar": "Replace informal hype with your exact engineering scope and impact.",
    "ninja": "Replace informal hype with concrete technical domain expertise.",
    "guru": "Specify exact systems mastered, mentored on, or architected.",
    "strong work ethic": "Back this up with concrete delivery consistency or ownership metrics.",
    "dynamic": "State the specific scope, adaptability, or pace of the role.",
}

WEAK_OWNERSHIP_PHRASES: List[Tuple[re.Pattern, str, str]] = [
    (
        re.compile(r"\b(?:was|were|am|is)?\s*responsible for\b", re.IGNORECASE),
        "responsible for",
        "Replace 'responsible for' with a direct ownership verb like 'Led', 'Owned', 'Built', or 'Managed'.",
    ),
    (
        re.compile(r"\b(?:was|were)\s+tasked with\b", re.IGNORECASE),
        "was tasked with",
        "Replace 'was tasked with' with active execution (e.g., 'Executed', 'Delivered', 'Implemented').",
    ),
    (
        re.compile(r"\b(?:was|were)\s+involved in\b", re.IGNORECASE),
        "was involved in",
        "Clarify your exact contribution with an active verb (e.g., 'Contributed to', 'Co-designed', 'Built').",
    ),
    (
        re.compile(r"\b(?:assisted|helped)\s+(?:with|in)\b", re.IGNORECASE),
        "assisted with / helped with",
        "Specify what you personally built or improved (e.g., 'Supported', 'Automated', 'Co-developed').",
    ),
]

PASSIVE_VERB_ALTERNATIVES: Dict[str, str] = {
    "built": "Built",
    "created": "Created",
    "developed": "Developed",
    "designed": "Designed",
    "implemented": "Implemented",
    "managed": "Managed",
    "led": "Led",
    "deployed": "Deployed",
    "tested": "Tested",
    "maintained": "Maintained",
    "analyzed": "Analyzed",
    "automated": "Automated",
    "improved": "Improved",
    "architected": "Architected",
    "handled": "Owned / Handled",
    "written": "Authored",
    "delivered": "Delivered",
}

PASSIVE_AUX_RE = re.compile(
    r"\b(?:was|were|is|are|been|be)\s+("
    + "|".join(PASSIVE_VERB_ALTERNATIVES.keys())
    + r")\b(?:\s+by\b)?",
    re.IGNORECASE,
)

_BUZZWORD_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
    (
        phrase,
        re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", re.IGNORECASE),
        advice,
    )
    for phrase, advice in CLICHE_BUZZWORDS.items()
]


def _looks_like_skill_csv(text: str) -> bool:
    """Skip comma/pipe-separated skill lists when measuring sentence length."""
    comma_parts = [p.strip() for p in re.split(r"[,|•;]", text) if p.strip()]
    return len(comma_parts) >= 5 and all(len(p.split()) <= 4 for p in comma_parts)


def audit_resume_clarity(
    resume_text: Optional[str],
    max_sentence_words: int = DEFAULT_MAX_SENTENCE_WORDS,
) -> Dict[str, Any]:
    """Detect buzzwords, passive voice, and overly long sentences with line-level advice."""
    raw = (resume_text or "").strip()
    if not raw:
        return {
            "clarity_score": 0,
            "rating": "No Content",
            "counts": {
                "buzzwords": 0,
                "passive_voice": 0,
                "long_sentences": 0,
                "total_issues": 0,
            },
            "buzzwords": [],
            "passive_constructions": [],
            "long_sentences": [],
            "line_suggestions": [],
            "recommendations": ["Upload or paste resume content to run clarity diagnostics."],
        }

    buzzwords: List[Dict[str, Any]] = []
    passive_constructions: List[Dict[str, Any]] = []
    long_sentences: List[Dict[str, Any]] = []
    line_suggestions: List[Dict[str, Any]] = []

    for line_num, raw_line in enumerate(raw.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        # 1. Cliché buzzword checks
        for phrase, pattern, advice in _BUZZWORD_PATTERNS:
            if pattern.search(line):
                buzzwords.append({
                    "line_number": line_num,
                    "phrase": phrase,
                    "text": line[:160],
                    "suggestion": advice,
                })
                line_suggestions.append({
                    "line_number": line_num,
                    "category": "Buzzword / Cliché",
                    "matched": phrase,
                    "original_line": line[:160],
                    "suggestion": advice,
                })

        # 2. Weak ownership & passive voice constructions
        matched_passive_on_line = False
        for pattern, label, advice in WEAK_OWNERSHIP_PHRASES:
            m = pattern.search(line)
            if m:
                matched_text = m.group(0).strip()
                passive_constructions.append({
                    "line_number": line_num,
                    "phrase": matched_text,
                    "text": line[:160],
                    "suggestion": advice,
                })
                line_suggestions.append({
                    "line_number": line_num,
                    "category": "Passive / Weak Phrasing",
                    "matched": matched_text,
                    "original_line": line[:160],
                    "suggestion": advice,
                })
                matched_passive_on_line = True
                break

        if not matched_passive_on_line:
            pm = PASSIVE_AUX_RE.search(line)
            if pm:
                verb = pm.group(1).lower()
                active_alt = PASSIVE_VERB_ALTERNATIVES.get(verb, verb.capitalize())
                matched_text = pm.group(0).strip()
                advice = f"Rewrite in active voice starting with '{active_alt}' instead of '{matched_text}'."
                passive_constructions.append({
                    "line_number": line_num,
                    "phrase": matched_text,
                    "text": line[:160],
                    "suggestion": advice,
                })
                line_suggestions.append({
                    "line_number": line_num,
                    "category": "Passive Voice",
                    "matched": matched_text,
                    "original_line": line[:160],
                    "suggestion": advice,
                })

        # 3. Overly long sentence / bullet check
        clean_for_words = line.lstrip("•▪●◦■-* \t")
        if not _looks_like_skill_csv(clean_for_words):
            sentences = [seg.strip() for seg in re.split(r"(?<=[.!?])\s+", clean_for_words) if seg.strip()]
            for sent in sentences:
                words = sent.split()
                if len(words) > max_sentence_words:
                    advice = (
                        f"Sentence has {len(words)} words (recommended <= {max_sentence_words}). "
                        "Split into concise 1-line impact bullets leading with an active verb."
                    )
                    long_sentences.append({
                        "line_number": line_num,
                        "word_count": len(words),
                        "text": sent[:160],
                        "suggestion": advice,
                    })
                    line_suggestions.append({
                        "line_number": line_num,
                        "category": "Long Sentence",
                        "matched": f"{len(words)} words",
                        "original_line": sent[:160],
                        "suggestion": advice,
                    })

    # Compute bounded 0-100 clarity score
    buzz_penalty = min(35, len(buzzwords) * 8)
    passive_penalty = min(35, len(passive_constructions) * 7)
    length_penalty = min(30, len(long_sentences) * 6)
    clarity_score = max(0, 100 - buzz_penalty - passive_penalty - length_penalty)

    if clarity_score >= 85:
        rating = "Crisp & Action-Oriented"
    elif clarity_score >= 65:
        rating = "Good (Minor Phrasing Improvements)"
    elif clarity_score >= 40:
        rating = "Needs Active Voice Polish"
    else:
        rating = "Buzzword / Passive Heavy"

    recommendations: List[str] = []
    if buzzwords:
        recommendations.append(
            f"Replace {len(buzzwords)} vague buzzword(s) with concrete actions and measurable outcomes."
        )
    if passive_constructions:
        recommendations.append(
            f"Convert {len(passive_constructions)} passive or weak-ownership phrase(s) into active first-person bullets (e.g., 'Built', 'Led', 'Optimized')."
        )
    if long_sentences:
        recommendations.append(
            f"Shorten {len(long_sentences)} overly long sentence(s) (> {max_sentence_words} words) for faster recruiter scanning."
        )
    if not recommendations:
        recommendations.append(
            "Excellent tone and clarity! Your bullets avoid clichés, use active phrasing, and stay concise."
        )

    return {
        "clarity_score": clarity_score,
        "rating": rating,
        "counts": {
            "buzzwords": len(buzzwords),
            "passive_voice": len(passive_constructions),
            "long_sentences": len(long_sentences),
            "total_issues": len(buzzwords) + len(passive_constructions) + len(long_sentences),
        },
        "buzzwords": buzzwords,
        "passive_constructions": passive_constructions,
        "long_sentences": long_sentences,
        "line_suggestions": line_suggestions,
        "recommendations": recommendations,
    }
