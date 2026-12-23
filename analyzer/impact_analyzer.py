"""Quantifiable Impact & Achievement Metrics Engine (Google XYZ & STAR Bullet Analysis)."""

import re
from typing import Any, Dict, List, Optional

ACTION_VERBS = {
    "accelerated", "achieved", "architected", "automated", "boosted", "built",
    "created", "cut", "decreased", "delivered", "deployed", "designed",
    "developed", "drove", "eliminated", "engineered", "enhanced", "established",
    "expanded", "improved", "increased", "initiated", "launched", "led",
    "mentored", "migrated", "modernized", "optimized", "orchestrated", "pioneered",
    "reduced", "refactored", "redesigned", "resolved", "scaled", "shipped",
    "spearheaded", "streamlined", "transformed", "upgraded",
}

TECH_PATTERN = re.compile(
    r"\b(python|java|javascript|typescript|react|node\.?js|fastapi|flask|django|"
    r"sql|postgres|postgresql|mysql|mongodb|redis|kafka|docker|kubernetes|k8s|"
    r"aws|gcp|azure|ci/cd|github actions|graphql|rest|api|apis|microservices|"
    r"tensorflow|pytorch|ml|llm|rag|cache|caching|indexing|pipeline|etl)\b",
    re.IGNORECASE,
)

PASSIVE_DUTY_PATTERN = re.compile(
    r"^\s*(responsible for|tasked with|worked on|helped with|assisted in|"
    r"duties included|participated in|handled)\b",
    re.IGNORECASE,
)

CATEGORY_PATTERNS = {
    "performance_latency": [
        re.compile(r"\b\d+(?:\.\d+)?\s*x\s*(?:faster|speedup|improvement|throughput|latency)?\b", re.IGNORECASE),
        re.compile(r"\b(?:latency|load time|response time|runtime|execution time|query time|throughput|p95|p99)\b.{0,35}\b\d+(?:\.\d+)?\s*(?:%|\b(?:ms|s|sec|seconds|x)\b)", re.IGNORECASE),
        re.compile(r"\bfrom\s+\d+(?:\.\d+)?\s*(?:ms|s|sec|minutes|hrs?)\s+to\s+\d+(?:\.\d+)?\s*(?:ms|s|sec|minutes|hrs?)\b", re.IGNORECASE),
    ],
    "financial_business": [
        re.compile(r"(?:[$₹€£]\s*\d+(?:[.,]\d+)?\s*(?:[kmb]|lakh|crore|million|billion)?\b)", re.IGNORECASE),
        re.compile(r"\b(?:revenue|cost|budget|savings|arr|mrr|roi|profit|spend)\b.{0,30}\b\d+(?:\.\d+)?\s*%", re.IGNORECASE),
    ],
    "quality_reliability": [
        re.compile(r"\b(?:uptime|availability|sla|slo)\b.{0,20}\b\d+(?:\.\d+)?\s*%", re.IGNORECASE),
        re.compile(r"\b\d+(?:\.\d+)?\s*%\s*(?:uptime|coverage|accuracy|precision|recall|f1)\b", re.IGNORECASE),
        re.compile(r"\b(?:coverage|error rate|bug|bugs|defects|crashes|failures)\b.{0,30}\b\d+(?:\.\d+)?\s*%", re.IGNORECASE),
        re.compile(r"\bfrom\s+\d+(?:\.\d+)?%\s+to\s+\d+(?:\.\d+)?%", re.IGNORECASE),
    ],
    "team_leadership": [
        re.compile(r"\b(?:mentored|managed|led|supervised|coached|trained|coordinated)\s+(?:a\s+)?(?:cross-functional\s+)?(?:team\s+of\s+)?\d+\+?\s*(?:engineers|developers|interns|members|people|peers)?\b", re.IGNORECASE),
    ],
    "scale_volume": [
        re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:k|m|b|\+|million|billion)?\s*(?:dau|mau|users|customers|requests/day|req/s|rps|qps|transactions|events|records|microservices|services|endpoints|students)\b", re.IGNORECASE),
        re.compile(r"\b\d+(?:\.\d+)?\s*%"),
    ],
}


def extract_bullets(section_text: str) -> List[str]:
    """Split a resume section into clean, individual bullet/accomplishment statements."""
    if not section_text or not section_text.strip():
        return []

    bullets: List[str] = []
    for raw_line in section_text.splitlines():
        line = re.sub(r"^\s*(?:[•\-*▪◦‣]|\d+[.)])\s*", "", raw_line).strip()
        if not line or len(line.split()) < 3:
            continue
        # Skip pure heading/date-only lines like "Software Engineer | Jan 2022 - Present"
        if re.match(r"^[A-Za-z\s,&/.-]+\|\s*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|\d{4})", line, re.IGNORECASE):
            if len(line.split()) <= 10:
                continue
        bullets.append(line)
    return bullets


def classify_bullet_metrics(bullet: str) -> Dict[str, Any]:
    """Extract and classify quantifiable metrics, action verbs, and XYZ/STAR compliance for one bullet."""
    matched_categories: List[str] = []
    matched_tokens: List[str] = []

    for category, patterns in CATEGORY_PATTERNS.items():
        for pattern in patterns:
            found = pattern.findall(bullet)
            if found:
                if category not in matched_categories:
                    matched_categories.append(category)
                for item in found:
                    token = item if isinstance(item, str) else " ".join(item)
                    token = token.strip()
                    if token and token not in matched_tokens:
                        matched_tokens.append(token)

    words = re.findall(r"[a-zA-Z]+", bullet.lower())
    first_word = words[0] if words else ""
    has_action_verb = first_word in ACTION_VERBS or any(w in ACTION_VERBS for w in words[:3])
    is_passive = bool(PASSIVE_DUTY_PATTERN.search(bullet))
    has_tech = bool(TECH_PATTERN.search(bullet))
    has_metric = len(matched_tokens) > 0

    if has_metric and has_action_verb and not is_passive:
        tier = "Strong XYZ / STAR"
    elif (has_action_verb and not is_passive) or (has_metric and not has_action_verb):
        tier = "Partial / Semi-Quantified"
    else:
        tier = "Passive / Duty-Based"

    rewrite_suggestion: Optional[str] = None
    if tier == "Passive / Duty-Based":
        rewrite_suggestion = (
            f"Converted passive duty into XYZ framework: "
            f"'Engineered [Module/Workflow] using [Technology], reducing [latency/errors] by [X%] for [N users].' "
            f"(Original: \"{bullet[:70]}{'...' if len(bullet) > 70 else ''}\")"
        )
    elif tier == "Partial / Semi-Quantified":
        rewrite_suggestion = (
            f"Add measurable outcome [Y] to complete XYZ framing: "
            f"'...achieving [X% speedup / $Y savings / Z active users].' "
            f"(Original: \"{bullet[:70]}{'...' if len(bullet) > 70 else ''}\")"
        )

    return {
        "text": bullet,
        "tier": tier,
        "has_metric": has_metric,
        "has_action_verb": has_action_verb and not is_passive,
        "has_technology": has_tech,
        "categories": matched_categories,
        "metrics": matched_tokens,
        "rewrite_suggestion": rewrite_suggestion,
    }


def _analyze_bullet_group(bullets: List[str]) -> Dict[str, Any]:
    analyzed = [classify_bullet_metrics(b) for b in bullets]
    total = len(analyzed)
    if total == 0:
        return {
            "total_bullets": 0,
            "quantified_bullets": 0,
            "impact_density_ratio": 0.0,
            "impact_score": 0,
            "tier_counts": {
                "Strong XYZ / STAR": 0,
                "Partial / Semi-Quantified": 0,
                "Passive / Duty-Based": 0,
            },
            "bullets": [],
            "rewrite_suggestions": [],
        }

    quantified = sum(1 for item in analyzed if item["has_metric"])
    tier_counts = {
        "Strong XYZ / STAR": sum(1 for item in analyzed if item["tier"] == "Strong XYZ / STAR"),
        "Partial / Semi-Quantified": sum(1 for item in analyzed if item["tier"] == "Partial / Semi-Quantified"),
        "Passive / Duty-Based": sum(1 for item in analyzed if item["tier"] == "Passive / Duty-Based"),
    }

    density = round((quantified / total) * 100.0, 1)
    weighted_sum = (
        tier_counts["Strong XYZ / STAR"] * 100
        + tier_counts["Partial / Semi-Quantified"] * 55
        + tier_counts["Passive / Duty-Based"] * 15
    )
    score = int(round(weighted_sum / total))
    rewrites = [item["rewrite_suggestion"] for item in analyzed if item["rewrite_suggestion"]][:5]

    return {
        "total_bullets": total,
        "quantified_bullets": quantified,
        "impact_density_ratio": density,
        "impact_score": score,
        "tier_counts": tier_counts,
        "bullets": analyzed,
        "rewrite_suggestions": rewrites,
    }


def analyze_quantifiable_impact(
    experience_text: str = "",
    projects_text: str = "",
) -> Dict[str, Any]:
    """Analyze quantifiable impact & XYZ/STAR compliance across Experience and Projects."""
    exp_bullets = extract_bullets(experience_text)
    proj_bullets = extract_bullets(projects_text)

    exp_result = _analyze_bullet_group(exp_bullets)
    proj_result = _analyze_bullet_group(proj_bullets)
    combined = _analyze_bullet_group(exp_bullets + proj_bullets)

    category_breakdown = {cat: 0 for cat in CATEGORY_PATTERNS}
    for item in combined["bullets"]:
        for cat in item["categories"]:
            category_breakdown[cat] += 1

    return {
        "overall_impact_score": combined["impact_score"],
        "impact_density_ratio": combined["impact_density_ratio"],
        "total_bullets": combined["total_bullets"],
        "quantified_bullets": combined["quantified_bullets"],
        "tier_counts": combined["tier_counts"],
        "category_breakdown": category_breakdown,
        "experience": exp_result,
        "projects": proj_result,
        "rewrite_suggestions": combined["rewrite_suggestions"],
    }
