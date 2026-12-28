"""Resume improvement recommendations (issue #18).

Simple rules read the resume text and give advice for each section.
Two safety rules:
1. Advice is based only on what is (or is not) in the resume.
2. Examples use [placeholders]. We never invent skills, jobs or numbers.
"""

import re

from analyzer.portfolio_validator import validate_portfolio
from analyzer.section_detector import detect_present_headings, normalize_heading
from analyzer.skills_extractor import extract_skills, filter_skills_in_text

_SECTION_KEY_MAP = {
    "summary": "summary",
    "objective": "summary",
    "skills": "skills",
    "education": "education",
    "experience": "experience",
    "internships": "experience",
    "projects": "projects",
}

# Heading names we look for. Each one maps to a section.
HEADINGS = {
    "summary": ["summary", "professional summary", "profile summary",
                "career objective", "objective", "profile", "about me"],
    "skills": ["skills", "technical skills"],
    "education": ["education", "academic background"],
    "experience": ["experience", "work experience", "professional experience",
                   "internship", "internships", "work history"],
    "projects": ["projects", "academic projects", "personal projects"],
}

# Advice (and example) when a whole section is missing.
MISSING_ADVICE = {
    "summary": ("No summary section found. A 2-3 line summary helps "
                "recruiters understand you quickly.",
                "[Your degree or field] student with hands-on experience in "
                "[skills you really have]. Looking for [role you want]."),
    "skills": ("No Skills section found. Add one so recruiters can find "
               "your skills quickly.",
               "Skills: [language 1], [language 2], [tool 1]"),
    "education": ("No Education section found.",
                  "[Degree], [College], [Start year] - [End year]"),
    "experience": ("No Experience or Internship section found. If you have "
                   "none yet, focus on projects. Do not add experience you "
                   "do not have.", ""),
    "projects": ("No Projects section found. Projects show your skills, even "
                 "without work experience.",
                 "[Project name]: [what it does], built with [technologies]. "
                 "Link: [your link]"),
}

WEAK_PHRASES = ["responsible for", "worked on", "helped with",
                "involved in", "assisted in", "tasked with"]


def _item(tip, example=""):
    return {"tip": tip, "example": example}


def _split_sections(text):
    """Split the resume into {"skills": "...", "education": "...", ...}.

    Uses canonical heading normalization so headings like ``## Skills`` or
    ``Tech Stack`` match consistently with ``section_detector``.
    Sections that are not found are not in the result.
    """
    text = text or ""
    sections, current = {}, None

    for line in text.splitlines():
        matched = normalize_heading(line)
        if matched is not None:
            mapped = _SECTION_KEY_MAP.get(matched)
            if mapped:
                current = mapped
                sections.setdefault(current, [])
            else:
                current = None
        elif current:
            sections[current].append(line.strip())

    return {key: "\n".join(lines).strip() for key, lines in sections.items()}


def _weak_lines(section_text):
    """Find description lines that start with a weak phrase (max 3)."""
    items = []

    for line in section_text.splitlines():
        text = line.strip("•-*· \t")

        for phrase in WEAK_PHRASES:
            rest = text[len(phrase):].strip()

            if text.lower().startswith(phrase) and rest:
                items.append(_item(
                    f'"{text}" starts with a weak phrase. Start with a strong '
                    "action verb (like Built, Improved or Managed) that is "
                    "true for you, in past tense.",
                    f"[Action verb] {rest}",
                ))
                break

    return items[:3]


def _contact_tips(text, extracted_links=None):
    tips = []

    has_email = bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text))
    has_phone = bool(re.search(r"\d[\d\s()-]{8,}\d", text))
    has_profile = "linkedin.com" in text.lower() or "github.com" in text.lower()

    if extracted_links:
        has_email = has_email or bool(extracted_links.get("emails"))
        has_phone = has_phone or bool(extracted_links.get("phone_numbers"))
        has_profile = has_profile or bool(
            extracted_links.get("linkedin_urls") or extracted_links.get("github_urls")
        )

    if not has_email:
        tips.append(_item("No email address found. Recruiters need a way "
                          "to contact you.", "Email: [your.name@example.com]"))

    if not has_phone:
        tips.append(_item("No phone number found.", "Phone: [your number]"))

    if not has_profile:
        tips.append(_item("Add a LinkedIn or GitHub link so recruiters can "
                          "see your work.", "GitHub: github.com/[your-username]"))

    if extracted_links and any(
        link.get("category") in ("email", "phone", "linkedin", "github")
        for link in extracted_links.get("embedded_only_links", [])
    ):
        tips.append(_item(
            "Some contact or profile links are embedded behind anchor text without "
            "visible URLs. Add plain-text links so all ATS parsers can read them.",
            "LinkedIn: linkedin.com/in/[your-username]",
        ))

    return tips


def _skills_tips(skills):
    count = len([s for s in re.split(r"[,\n|•;]", skills) if s.strip()])

    if count >= 4:
        return []

    return [_item(f"Only {count} skill(s) are listed. List the languages and "
                  "tools you really use.", "Languages: [...] | Tools: [...]")]


def _education_tips(education):
    if re.search(r"(19|20)\d{2}", education):
        return []

    return [_item("Your education has no year. Add when you studied or will "
                  "graduate.", "[Degree], [College], [Start year] - [End year]")]


def _experience_tips(experience):
    tips = _weak_lines(experience)

    if not re.search(r"\d", experience):
        tips.append(_item("No numbers found. Add measurable results only if "
                          "you have real ones (users, speed, size).",
                          "[What you did], which [improved something] by "
                          "[number]% (only if true)"))

    return tips


def _project_tips(projects, found_skills=None):
    tips = _weak_lines(projects)

    detected = (
        filter_skills_in_text(projects, found_skills)
        if found_skills is not None
        else extract_skills(projects)
    )
    if not detected:
        tips.append(_item("Your projects do not mention any technologies. "
                          "Say what you used in each one.",
                          "[Project name]: [what it does] using [technologies]"))

    return tips


# What to check inside each section that exists (also sets the order).
CHECKS = {
    "summary": lambda text: [],
    "skills": _skills_tips,
    "education": _education_tips,
    "experience": _experience_tips,
    "projects": _project_tips,
}


def _ordered_experience_text(exp_text, intern_text, text=""):
    """Combine experience and internships in document order, including interleaved blocks."""
    if not (exp_text and intern_text):
        return exp_text or intern_text

    if not text:
        return f"{exp_text}\n{intern_text}"

    blocks = []
    current_key = None
    current_count = 0
    first_key = None

    for line in text.splitlines():
        matched = normalize_heading(line)
        if matched is not None:
            if current_key is not None:
                blocks.append((current_key, current_count))
                current_key = None
                current_count = 0
            if matched in ("experience", "internships"):
                current_key = matched
                if first_key is None:
                    first_key = matched
        elif current_key is not None and line.strip():
            current_count += 1

    if current_key is not None:
        blocks.append((current_key, current_count))

    exp_lines = [l for l in exp_text.splitlines() if l.strip()]
    intern_lines = [l for l in intern_text.splitlines() if l.strip()]
    expected_exp = sum(cnt for key, cnt in blocks if key == "experience")
    expected_intern = sum(cnt for key, cnt in blocks if key == "internships")

    if blocks and expected_exp == len(exp_lines) and expected_intern == len(intern_lines):
        ordered_lines = []
        exp_idx = 0
        intern_idx = 0
        for key, cnt in blocks:
            if key == "experience":
                ordered_lines.extend(exp_lines[exp_idx:exp_idx + cnt])
                exp_idx += cnt
            else:
                ordered_lines.extend(intern_lines[intern_idx:intern_idx + cnt])
                intern_idx += cnt
        return "\n".join(ordered_lines)

    if first_key == "internships":
        return f"{intern_text}\n{exp_text}"
    return f"{exp_text}\n{intern_text}"


def _sections_from_precomputed(resume_sections, text="", present_headings=None):
    """Map canonical section_detector output into recommendation section blocks."""
    if not resume_sections:
        return {}

    headings = present_headings
    if headings is None:
        tracked_keys = ("summary", "objective", "skills", "education", "projects", "experience", "internships")
        empty_present_keys = [
            k for k in tracked_keys
            if k in resume_sections and not (resume_sections.get(k) or "").strip()
        ]
        if text and empty_present_keys:
            headings = detect_present_headings(text) & set(empty_present_keys)
        else:
            headings = set()

    mapped = {}

    summary_parts = [
        (resume_sections.get("summary") or "").strip(),
        (resume_sections.get("objective") or "").strip(),
    ]
    summary_text = "\n".join(part for part in summary_parts if part)
    if summary_text or "summary" in headings or "objective" in headings:
        mapped["summary"] = summary_text

    for key in ("skills", "education", "projects"):
        sec_text = (resume_sections.get(key) or "").strip()
        if sec_text or key in headings:
            mapped[key] = sec_text

    exp_text = (resume_sections.get("experience") or "").strip()
    intern_text = (resume_sections.get("internships") or "").strip()
    combined_exp = _ordered_experience_text(exp_text, intern_text, text=text)
    if combined_exp or "experience" in headings or "internships" in headings:
        mapped["experience"] = combined_exp

    return mapped


def generate_recommendations(
    text,
    extracted_links=None,
    resume_sections=None,
    found_skills=None,
    present_headings=None,
):
    """Return a list like [{"section": "Skills", "tips": [{tip, example}]}].

    Sections with nothing to improve are left out.
    (The key is "tips", not "items": Jinja would read "items" as dict.items.)
    """
    text = text or ""
    sections = (
        _sections_from_precomputed(
            resume_sections,
            text=text,
            present_headings=present_headings,
        )
        if resume_sections is not None
        else _split_sections(text)
    )
    portfolio_audit = validate_portfolio(text, check_reachability=False)
    blocks = [("Contact", _contact_tips(text, extracted_links=extracted_links))]

    if portfolio_audit["feedback"]:
        blocks.append((
            "Portfolio & Links",
            [_item(entry["tip"], entry["example"]) for entry in portfolio_audit["feedback"]],
        ))

    for key, check in CHECKS.items():
        if key in sections:
            if key == "projects":
                blocks.append((key.title(), _project_tips(sections[key], found_skills=found_skills)))
            else:
                blocks.append((key.title(), check(sections[key])))
        else:
            blocks.append((key.title(), [_item(*MISSING_ADVICE[key])]))

    return [{"section": name, "tips": tips} for name, tips in blocks if tips]