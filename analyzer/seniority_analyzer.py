"""Work Experience Seniority & Career Progression Analyzer (Issue #109)."""

from datetime import date
import re
from typing import Any, Dict, List, Optional, Tuple

MONTH_MAP: Dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

SENIORITY_TIERS = {
    1: "Tier 1: Intern / Working Student",
    2: "Tier 2: Junior / Associate Engineer",
    3: "Tier 3: Mid-Level Engineer",
    4: "Tier 4: Senior Engineer",
    5: "Tier 5: Staff / Lead / Principal Engineer",
    6: "Tier 6: Management / Engineering Director",
}

DATE_RANGE_PATTERN = re.compile(
    r"(?P<start>(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}|\d{4})"
    r"\s*(?:-|–|—|to)\s*"
    r"(?P<end>(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}|"
    r"\d{4}|Present|Current|Now)",
    re.IGNORECASE,
)

ROLE_MIN_YEARS: Dict[str, float] = {
    "Senior DevOps Engineer": 5.0,
    "Staff Software Engineer": 8.0,
    "Engineering Manager": 6.0,
    "Backend Developer": 0.0,
    "Frontend Developer": 0.0,
    "Full Stack Developer": 1.0,
    "Data Scientist": 1.0,
    "Machine Learning Engineer": 1.0,
    "DevOps Engineer": 2.0,
}


def _parse_month_year(token: str, is_end: bool = False, now: Optional[date] = None) -> Optional[int]:
    """Convert a date token into an absolute zero-based month index (year * 12 + month - 1)."""
    clean = token.strip().lower()
    ref = now or date.today()
    if clean in {"present", "current", "now"}:
        return ref.year * 12 + (ref.month - 1)

    m = re.match(r"^([a-z]+)\s+(\d{4})$", clean)
    if m:
        month_num = MONTH_MAP.get(m.group(1))
        year = int(m.group(2))
        if month_num:
            return year * 12 + (month_num - 1)

    y = re.match(r"^(\d{4})$", clean)
    if y:
        year = int(y.group(1))
        month_num = 12 if is_end else 1
        return year * 12 + (month_num - 1)
    return None


def merge_date_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping or adjacent month intervals [(start_idx, end_idx)]."""
    if not intervals:
        return []
    ordered = sorted((min(s, e), max(s, e)) for s, e in intervals)
    merged: List[Tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def format_duration(total_months: int) -> str:
    years = total_months // 12
    months = total_months % 12
    parts: List[str] = []
    if years:
        parts.append(f"{years} yr" + ("s" if years != 1 else ""))
    if months or not parts:
        parts.append(f"{months} mo" + ("s" if months != 1 else ""))
    return " ".join(parts)


def classify_title_seniority(title: str, net_years: float = 0.0) -> Dict[str, Any]:
    """Classify a job title and tenure into canonical seniority tier 1..6."""
    low = (title or "").lower()

    if any(k in low for k in ["director", "vp ", "vice president", "cto", "head of engineering", "engineering manager", "manager"]):
        tier_num = 6
    elif any(k in low for k in ["staff", "principal", "distinguished", "fellow", "architect", "tech lead", "lead"]):
        tier_num = 5
    elif any(k in low for k in ["senior", "sr.", "sr "]):
        tier_num = 4
    elif any(k in low for k in ["intern", "internship", "working student", "trainee", "apprentice", "co-op"]):
        tier_num = 1
    elif any(k in low for k in ["junior", "jr.", "jr ", "associate", "entry", "graduate"]):
        tier_num = 2
    else:
        if net_years >= 8.0:
            tier_num = 5
        elif net_years >= 5.0:
            tier_num = 4
        elif net_years >= 2.0:
            tier_num = 3
        else:
            tier_num = 2

    return {
        "level": tier_num,
        "label": SENIORITY_TIERS[tier_num],
        "is_internship": tier_num == 1,
    }


def extract_experience_entries(
    experience_text: str,
    now: Optional[date] = None,
) -> List[Dict[str, Any]]:
    """Parse company, title, and date ranges from experience text lines."""
    if not experience_text or not experience_text.strip():
        return []

    entries: List[Dict[str, Any]] = []
    for raw_line in experience_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("-", "•", "*", "▪", "◦")):
            continue
        match = DATE_RANGE_PATTERN.search(line)
        if not match:
            continue

        start_idx = _parse_month_year(match.group("start"), is_end=False, now=now)
        end_idx = _parse_month_year(match.group("end"), is_end=True, now=now)
        if start_idx is None or end_idx is None or end_idx < start_idx:
            continue

        prefix = line[: match.start()].strip(" |,-–—@()")
        title = prefix
        company = ""
        if "|" in prefix:
            parts = [p.strip() for p in prefix.split("|") if p.strip()]
            title = parts[0] if parts else prefix
            company = parts[1] if len(parts) > 1 else ""
        elif " at " in prefix.lower():
            parts = re.split(r"\s+at\s+", prefix, maxsplit=1, flags=re.IGNORECASE)
            title = parts[0].strip()
            company = parts[1].strip() if len(parts) > 1 else ""
        elif "," in prefix:
            parts = [p.strip() for p in prefix.split(",", 1)]
            title = parts[0]
            company = parts[1] if len(parts) > 1 else ""

        months = end_idx - start_idx + 1
        title_info = classify_title_seniority(title)
        entries.append({
            "title": title or "Software Engineer",
            "company": company,
            "start_idx": start_idx,
            "end_idx": end_idx,
            "months": months,
            "level": title_info["level"],
            "tier_label": title_info["label"],
            "is_internship": title_info["is_internship"],
        })

    return entries


def detect_promotions(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Detect internal promotions where multiple titles occur at the same company."""
    by_company: Dict[str, List[Dict[str, Any]]] = {}
    for entry in entries:
        comp = re.sub(r"[^a-z0-9]+", "", (entry.get("company") or "").lower())
        if not comp:
            continue
        by_company.setdefault(comp, []).append(entry)

    promotions: List[Dict[str, Any]] = []
    for comp_entries in by_company.values():
        if len(comp_entries) < 2:
            continue
        ordered = sorted(comp_entries, key=lambda e: (e["start_idx"], e["level"]))
        for prev, curr in zip(ordered, ordered[1:]):
            if curr["level"] > prev["level"] or curr["title"].lower() != prev["title"].lower():
                promotions.append({
                    "company": curr["company"] or prev["company"],
                    "from_title": prev["title"],
                    "to_title": curr["title"],
                    "level_gain": max(0, curr["level"] - prev["level"]),
                })
    return promotions


def analyze_career_gaps(
    merged_intervals: List[Tuple[int, int]],
    threshold_months: int = 6,
) -> List[Dict[str, Any]]:
    """Identify unexplained employment gaps exceeding threshold_months."""
    if len(merged_intervals) < 2:
        return []
    gaps: List[Dict[str, Any]] = []
    ordered = sorted(merged_intervals)
    for (_, prev_end), (next_start, _) in zip(ordered, ordered[1:]):
        gap_months = next_start - prev_end - 1
        if gap_months > threshold_months:
            gaps.append({
                "gap_months": gap_months,
                "duration": format_duration(gap_months),
                "advisory": (
                    f"Detected a {gap_months}-month gap between roles. Consider adding context "
                    f"(e.g., independent open-source work, upskilling, sabbatical, or consulting)."
                ),
            })
    return gaps


def evaluate_role_seniority_fit(
    net_years: float,
    seniority_level: int,
    target_role: str,
) -> Dict[str, Any]:
    """Compare candidate tenure & seniority against target role expectations."""
    role_low = (target_role or "").lower()
    required_years = ROLE_MIN_YEARS.get(target_role, None)
    if required_years is None:
        if any(k in role_low for k in ["staff", "principal"]):
            required_years = 8.0
        elif any(k in role_low for k in ["senior", "sr.", "lead", "architect"]):
            required_years = 5.0
        elif "manager" in role_low or "director" in role_low:
            required_years = 6.0
        else:
            required_years = 0.0

    if required_years == 0.0:
        alignment_score = 100
        status = "Aligned"
        warning = None
    elif net_years >= required_years:
        alignment_score = 100
        status = "Aligned"
        warning = None
    else:
        ratio = max(0.0, min(1.0, net_years / required_years))
        alignment_score = int(round(ratio * 100))
        status = "Under-Qualified Tenure"
        warning = (
            f"Target role '{target_role}' typically expects {required_years:.0f}+ years of net experience "
            f"(detected {net_years:.1f} yrs, {SENIORITY_TIERS[seniority_level]})."
        )

    return {
        "target_role": target_role,
        "required_years": required_years,
        "candidate_years": round(net_years, 2),
        "seniority_alignment_score": alignment_score,
        "status": status,
        "warning": warning,
    }


def analyze_career_seniority(
    experience_text: str = "",
    target_role: Optional[str] = None,
    now: Optional[date] = None,
) -> Dict[str, Any]:
    """Full seniority, net non-overlapping tenure, promotion, and gap analysis."""
    entries = extract_experience_entries(experience_text, now=now)
    gross_months = sum(e["months"] for e in entries)

    all_intervals = [(e["start_idx"], e["end_idx"]) for e in entries]
    ft_intervals = [(e["start_idx"], e["end_idx"]) for e in entries if not e["is_internship"]]
    intern_intervals = [(e["start_idx"], e["end_idx"]) for e in entries if e["is_internship"]]

    merged_all = merge_date_intervals(all_intervals)
    merged_ft = merge_date_intervals(ft_intervals)
    merged_intern = merge_date_intervals(intern_intervals)

    net_months = sum(e - s + 1 for s, e in merged_all)
    full_time_months = sum(e - s + 1 for s, e in merged_ft)
    internship_months = sum(e - s + 1 for s, e in merged_intern)
    net_years = round(net_months / 12.0, 2)

    if entries:
        latest_entry = max(entries, key=lambda e: (e["end_idx"], e["level"]))
        tier_info = classify_title_seniority(latest_entry["title"], net_years=net_years)
    else:
        tier_info = classify_title_seniority("", net_years=0.0)

    promotions = detect_promotions(entries)
    gaps = analyze_career_gaps(merged_all, threshold_months=6)

    velocity_score = min(
        100,
        max(
            0,
            20 * tier_info["level"] + len(promotions) * 15 - len(gaps) * 10,
        ),
    ) if entries else 0

    role_alignment = (
        evaluate_role_seniority_fit(net_years, tier_info["level"], target_role)
        if target_role
        else None
    )

    return {
        "entries_count": len(entries),
        "entries": entries,
        "gross_months": gross_months,
        "net_months": net_months,
        "net_years": net_years,
        "net_formatted": format_duration(net_months),
        "full_time_months": full_time_months,
        "full_time_formatted": format_duration(full_time_months),
        "internship_months": internship_months,
        "internship_formatted": format_duration(internship_months),
        "seniority_level": tier_info["level"],
        "seniority_tier": tier_info["label"],
        "promotions": promotions,
        "career_velocity_score": velocity_score,
        "employment_gaps": gaps,
        "role_alignment": role_alignment,
    }
