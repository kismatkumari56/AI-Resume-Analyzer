"""Role-Specific Resume Scoring Profiles & Dynamic Weight Redistribution (Issue #161).

Calibrates resume evaluation weights to match target career stages and roles:
- default: Standard baseline weights (identical to calculate_resume_score)
- student_fresher: Emphasizes Projects, Education, and Technical Skills; Work Experience optional
- backend_fullstack: Emphasizes Technical Skills, Experience/Projects impact, and architecture signals
- data_ml_engineer: Prioritizes ML/Data stack, quantitative metrics, and Research/Projects
- senior_lead: Prioritizes Work Experience depth and Leadership/scale metrics; Projects optional

All profile weight matrices deterministically sum to 100 points.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from analyzer.resume_scorer import calculate_resume_score
from analyzer.skills_extractor import extract_skills

CATEGORIES = (
    "Contact Information",
    "Professional Summary",
    "Technical Skills",
    "Education",
    "Experience",
    "Projects",
    "Readability",
)

DEFAULT_WEIGHTS: Dict[str, int] = {
    "Contact Information": 10,
    "Professional Summary": 10,
    "Technical Skills": 20,
    "Education": 15,
    "Experience": 15,
    "Projects": 20,
    "Readability": 10,
}

SCORING_PROFILES: Dict[str, Dict[str, Any]] = {
    "default": {
        "key": "default",
        "label": "Standard Baseline",
        "description": "Balanced fixed weights across all standard resume sections.",
        "weights": dict(DEFAULT_WEIGHTS),
    },
    "student_fresher": {
        "key": "student_fresher",
        "label": "Student / Fresher",
        "description": "Prioritizes Projects, Education, and Technical Skills while treating formal Experience as optional.",
        "weights": {
            "Contact Information": 10,
            "Professional Summary": 10,
            "Technical Skills": 22,
            "Education": 20,
            "Experience": 5,
            "Projects": 25,
            "Readability": 8,
        },
    },
    "backend_fullstack": {
        "key": "backend_fullstack",
        "label": "Backend / Full Stack Engineer",
        "description": "Emphasizes Technical Skills, Experience & Projects impact, and system/API architecture metrics.",
        "weights": {
            "Contact Information": 8,
            "Professional Summary": 8,
            "Technical Skills": 26,
            "Education": 10,
            "Experience": 22,
            "Projects": 18,
            "Readability": 8,
        },
    },
    "data_ml_engineer": {
        "key": "data_ml_engineer",
        "label": "Data / ML Engineer",
        "description": "Prioritizes ML/AI frameworks, quantitative metrics, and Research/Publications/Projects.",
        "weights": {
            "Contact Information": 8,
            "Professional Summary": 8,
            "Technical Skills": 26,
            "Education": 14,
            "Experience": 16,
            "Projects": 20,
            "Readability": 8,
        },
    },
    "senior_lead": {
        "key": "senior_lead",
        "label": "Senior / Staff / Lead Engineer",
        "description": "Prioritizes Experience depth, leadership, and scale metrics while treating academic Projects as optional.",
        "weights": {
            "Contact Information": 8,
            "Professional Summary": 12,
            "Technical Skills": 20,
            "Education": 8,
            "Experience": 35,
            "Projects": 7,
            "Readability": 10,
        },
    },
}

ML_SKILLS = {
    "Python", "Machine Learning", "Deep Learning", "Artificial Intelligence",
    "NLP", "Computer Vision", "Data Analysis", "Pandas", "NumPy",
    "Matplotlib", "TensorFlow", "PyTorch", "Keras", "Scikit-Learn", "OpenCV", "SQL", "R",
}

BACKEND_FULLSTACK_SKILLS = {
    "Python", "Java", "Go", "JavaScript", "TypeScript", "React", "Angular", "Vue",
    "Next.js", "Node.js", "Express", "Flask", "Django", "FastAPI", "Spring Boot",
    "SQL", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Docker", "Kubernetes",
    "REST API", "GraphQL", "Microservices", "AWS",
}

METRIC_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?x\b|\b\d+[kKmMbB]\b|"
    r"\b\d{2,}\s*(?:users|requests|clients|queries|students|ms|seconds)\b",
    re.IGNORECASE,
)
LEADERSHIP_RE = re.compile(
    r"\b(?:led|mentored|architected|managed|spearheaded|directed|staff|principal|senior|lead|team\s+of\s+\d+)\b",
    re.IGNORECASE,
)
YEARS_EXP_RE = re.compile(r"\b(\d{1,2})\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)


def get_profile_weights(profile_key: str) -> Dict[str, int]:
    """Return validated 100-point weight matrix for a scoring profile."""
    if profile_key not in SCORING_PROFILES:
        raise ValueError(f"Unknown scoring profile: {profile_key!r}")
    weights = dict(SCORING_PROFILES[profile_key]["weights"])
    if sum(weights.values()) != 100:
        raise ValueError(f"Profile {profile_key!r} weights do not sum to 100.")
    return weights


def detect_best_profile(
    resume_text: Optional[str],
    job_description: Optional[str] = None,
    found_skills: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """Auto-select the most fitting scoring profile from resume and JD cues."""
    resume_low = (resume_text or "").lower()
    jd_low = (job_description or "").lower()
    combined = f"{jd_low}\n{resume_low}".strip()

    if not combined:
        return "default", "Empty input defaulted to standard baseline."

    skills = set(found_skills) if found_skills is not None else set(extract_skills(resume_text or ""))

    max_years = 0
    for m in YEARS_EXP_RE.findall(combined):
        try:
            max_years = max(max_years, int(m))
        except ValueError:
            pass

    has_senior_title = bool(
        re.search(r"\b(?:senior|sr\.?|staff\s+engineer|principal|tech\s+lead|engineering\s+manager|architect)\b", combined)
    )
    has_exp_section = bool(re.search(r"\b(?:work\s+experience|professional\s+experience|employment\s+history)\b", resume_low))
    has_student_cues = bool(
        re.search(r"\b(?:b\.?tech|b\.?e\.?|undergraduate|fresher|student|cgpa|gpa|internship|intern|expected\s+202[5-9]|semester)\b", combined)
    )

    ml_hits = len(skills & ML_SKILLS) + (
        2 if re.search(r"\b(?:machine\s+learning|data\s+scientist|ml\s+engineer|deep\s+learning|publications)\b", combined) else 0
    )
    backend_hits = len(skills & BACKEND_FULLSTACK_SKILLS) + (
        2 if re.search(r"\b(?:backend|full[- ]stack|microservices|rest\s+api)\b", combined) else 0
    )

    # 1. Senior / Lead detection takes priority when strong senior/multi-year signals appear
    if (has_senior_title or max_years >= 5) and not re.search(r"\b(?:intern(?:ship)?|fresher|entry[- ]level)\b", jd_low):
        return "senior_lead", "Detected senior/lead role cues or 5+ years of experience."

    # 2. Student / Fresher detection when academic/internship cues exist without senior experience
    if has_student_cues and (not has_exp_section or "intern" in resume_low) and max_years < 2:
        return "student_fresher", "Detected student/fresher or internship cues with early-career experience."

    # 3. Data / ML Engineer detection
    if ml_hits >= 4 and ml_hits >= backend_hits:
        return "data_ml_engineer", "Detected strong Data Science / Machine Learning focus."

    # 4. Backend / Full Stack detection
    if backend_hits >= 4:
        return "backend_fullstack", "Detected Backend / Full Stack architecture and framework stack."

    # 5. If no work experience heading exists alongside Projects & Education, lean student_fresher
    if not has_exp_section and "projects" in resume_low and "education" in resume_low:
        return "student_fresher", "Detected academic Projects and Education without formal Work Experience."

    return "default", "No strong role specialization detected; using standard baseline weights."


def _proportional_scale(raw_marks: int, raw_max: int, target_max: int) -> int:
    if raw_max <= 0 or target_max <= 0:
        return 0
    return min(target_max, max(0, round((raw_marks / raw_max) * target_max)))


def score_with_profile(
    resume_text: Optional[str],
    profile_key: str = "auto",
    job_description: Optional[str] = None,
    found_skills: Optional[List[str]] = None,
    *, baseline: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Score a resume using a specified or auto-detected profile and compute baseline deltas."""
    text = resume_text or ""
    text_lower = text.lower()
    if baseline is None:
        baseline = calculate_resume_score(text)
    baseline_score = baseline["score"]
    baseline_breakdown = dict(baseline["breakdown"])

    req_key = (profile_key or "auto").strip().lower()
    if req_key == "auto":
        resolved_key, auto_reason = detect_best_profile(
            text,
            job_description=job_description,
            found_skills=found_skills,
        )
        selection_mode = "auto"
    elif req_key in SCORING_PROFILES:
        resolved_key = req_key
        auto_reason = f"Explicitly selected '{SCORING_PROFILES[resolved_key]['label']}' profile."
        selection_mode = "explicit"
    else:
        resolved_key = "default"
        auto_reason = f"Unrecognized profile '{profile_key}'; reverted to Standard Baseline."
        selection_mode = "fallback"

    profile_meta = SCORING_PROFILES[resolved_key]
    weights = get_profile_weights(resolved_key)

    # Strict preservation of default scoring when 'default' is active
    if resolved_key == "default":
        category_deltas = {
            cat: {
                "baseline_marks": baseline_breakdown[cat],
                "baseline_max": DEFAULT_WEIGHTS[cat],
                "calibrated_marks": baseline_breakdown[cat],
                "calibrated_max": DEFAULT_WEIGHTS[cat],
                "weight_shift": 0,
                "marks_delta": 0,
            }
            for cat in CATEGORIES
        }
        return {
            "profile_key": "default",
            "profile_label": profile_meta["label"],
            "profile_description": profile_meta["description"],
            "selection_mode": selection_mode,
            "selection_reason": auto_reason,
            "weights": weights,
            "baseline_weights": dict(DEFAULT_WEIGHTS),
            "baseline_score": baseline_score,
            "baseline_breakdown": baseline_breakdown,
            "calibrated_score": baseline_score,
            "calibrated_breakdown": baseline_breakdown,
            "score_delta": 0,
            "category_deltas": category_deltas,
            "explanations": [
                "Standard Baseline active: all section weights match the default 100-point rubric."
            ],
        }

    # Compute profile-calibrated category scores
    skills = set(found_skills) if found_skills is not None else set(extract_skills(text))
    metrics_found = len(METRIC_RE.findall(text))
    leadership_hits = len(LEADERSHIP_RE.findall(text))

    calibrated_breakdown: Dict[str, int] = {}

    for cat in CATEGORIES:
        b_marks = baseline_breakdown.get(cat, 0)
        b_max = DEFAULT_WEIGHTS[cat]
        p_max = weights[cat]

        if cat in ("Contact Information", "Professional Summary", "Education", "Readability"):
            calibrated_breakdown[cat] = _proportional_scale(b_marks, b_max, p_max)

        elif cat == "Technical Skills":
            base_scaled = _proportional_scale(b_marks, b_max, p_max)
            # Boost Technical Skills for role-relevant stack depth
            if resolved_key == "data_ml_engineer":
                ml_bonus = min(4, len(skills & ML_SKILLS))
                base_scaled = min(p_max, max(base_scaled, round(len(skills) * 2.2) + ml_bonus))
            elif resolved_key == "backend_fullstack":
                be_bonus = min(4, len(skills & BACKEND_FULLSTACK_SKILLS))
                base_scaled = min(p_max, max(base_scaled, round(len(skills) * 2.2) + be_bonus))
            calibrated_breakdown[cat] = base_scaled

        elif cat == "Experience":
            if resolved_key == "student_fresher":
                # Experience is optional for students: grant full Experience credit if they have internships OR strong Projects
                has_proj_or_intern = (baseline_breakdown["Projects"] > 0) or ("intern" in text_lower)
                calibrated_breakdown[cat] = p_max if (b_marks > 0 or has_proj_or_intern) else 0
            elif resolved_key == "senior_lead":
                if b_marks > 0:
                    # Evaluate depth: base presence (22) + metrics (up to 7) + leadership cues (up to 6)
                    depth_pts = 22 + min(7, metrics_found * 3) + min(6, leadership_hits * 2)
                    calibrated_breakdown[cat] = min(p_max, depth_pts)
                else:
                    calibrated_breakdown[cat] = 0
            else:
                base_exp = _proportional_scale(b_marks, b_max, p_max)
                if b_marks > 0 and metrics_found >= 1:
                    base_exp = min(p_max, base_exp + 2)
                calibrated_breakdown[cat] = base_exp

        elif cat == "Projects":
            if resolved_key == "senior_lead":
                # Projects section is optional for senior/lead profiles when strong Work Experience exists
                if b_marks > 0 or baseline_breakdown["Experience"] > 0:
                    calibrated_breakdown[cat] = p_max
                else:
                    calibrated_breakdown[cat] = 0
            elif resolved_key == "data_ml_engineer":
                # Grant Publications / Research credit alongside Projects
                has_pub = bool(re.search(r"\b(?:publications?|research\s+papers?|ieee|arxiv)\b", text_lower))
                if b_marks > 0 or has_pub:
                    calibrated_breakdown[cat] = min(p_max, _proportional_scale(max(b_marks, 15 if has_pub else 0), b_max, p_max) + min(3, metrics_found))
                else:
                    calibrated_breakdown[cat] = 0
            else:
                calibrated_breakdown[cat] = _proportional_scale(b_marks, b_max, p_max)

    calibrated_score = sum(calibrated_breakdown.values())
    score_delta = calibrated_score - baseline_score

    category_deltas: Dict[str, Dict[str, Any]] = {}
    explanations: List[str] = []

    for cat in CATEGORIES:
        w_shift = weights[cat] - DEFAULT_WEIGHTS[cat]
        m_delta = calibrated_breakdown[cat] - baseline_breakdown[cat]
        category_deltas[cat] = {
            "baseline_marks": baseline_breakdown[cat],
            "baseline_max": DEFAULT_WEIGHTS[cat],
            "calibrated_marks": calibrated_breakdown[cat],
            "calibrated_max": weights[cat],
            "weight_shift": w_shift,
            "marks_delta": m_delta,
        }
        if w_shift > 0:
            explanations.append(
                f"{cat} max weight increased (+{w_shift} pts: {DEFAULT_WEIGHTS[cat]} → {weights[cat]})."
            )
        elif w_shift < 0:
            explanations.append(
                f"{cat} max weight reduced ({w_shift} pts: {DEFAULT_WEIGHTS[cat]} → {weights[cat]})."
            )

    if resolved_key == "student_fresher":
        explanations.append("Student / Fresher calibration treats formal Work Experience as optional and prioritizes Projects & Education.")
    elif resolved_key == "senior_lead":
        explanations.append("Senior / Lead calibration prioritizes Experience depth, leadership, and metrics while treating academic Projects as optional.")
    elif resolved_key == "data_ml_engineer":
        explanations.append("Data / ML calibration prioritizes ML frameworks, quantitative metrics, and research/project work.")
    elif resolved_key == "backend_fullstack":
        explanations.append("Backend / Full Stack calibration elevates Technical Skills and production Experience weight.")

    return {
        "profile_key": resolved_key,
        "profile_label": profile_meta["label"],
        "profile_description": profile_meta["description"],
        "selection_mode": selection_mode,
        "selection_reason": auto_reason,
        "weights": weights,
        "baseline_weights": dict(DEFAULT_WEIGHTS),
        "baseline_score": baseline_score,
        "baseline_breakdown": baseline_breakdown,
        "calibrated_score": calibrated_score,
        "calibrated_breakdown": calibrated_breakdown,
        "score_delta": score_delta,
        "category_deltas": category_deltas,
        "explanations": explanations,
    }
