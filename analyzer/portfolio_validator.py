"""GitHub & Project Link Live Structure & Signal Validator (Issue #188).

Extracts portfolio, GitHub, LinkedIn, and documentation URLs from resume text,
classifies them, validates syntax and optional HTTP reachability safely with
timeouts and offline-safe mockable hooks, and scores overall link completeness.
"""

import re
from typing import Any, Callable, Dict, List, Optional, Set
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

URL_EXTRACT_RE = re.compile(
    r"(?:https?:/{1,2}[^\s|,;)\]>]+|htp://[^\s|,;)\]>]+|"
    r"\b(?:www\.)?(?:github\.com|linkedin\.com|gitlab\.com|bitbucket\.org|"
    r"kaggle\.com|huggingface\.co|readthedocs\.io|readthedocs\.org|"
    r"medium\.com|dev\.to|vercel\.app|netlify\.app|github\.io)"
    r"(?:/[^\s|,;)\]>]*)?)",
    re.IGNORECASE,
)

DOCS_HOST_MARKERS = (
    "readthedocs.io",
    "readthedocs.org",
    "medium.com",
    "dev.to",
    "hashnode.dev",
    "kaggle.com",
    "huggingface.co",
    "pypi.org",
    "npmjs.com",
    "arxiv.org",
    "notion.site",
    "gitbook.io",
)

PLACEHOLDER_HANDLES: Set[str] = {
    "username",
    "your-username",
    "yourusername",
    "your-name",
    "yourname",
    "handle",
    "profile",
    "example",
    "test",
    "user",
    "placeholder",
    "none",
    "n/a",
    "john-doe",
}

PLACEHOLDER_HOSTS: Set[str] = {
    "example.com",
    "example.org",
    "yourwebsite.com",
    "yoursite.com",
    "localhost",
}

HttpProbeFn = Callable[[str, float], Dict[str, Any]]


def classify_link(url: str) -> str:
    """Classify a resume URL into GitHub, LinkedIn, Docs, or Portfolio."""
    raw = (url or "").strip()
    lower = raw.lower()
    normalized = raw if re.match(r"^https?://", lower) else f"https://{raw}"
    parsed = urlparse(normalized)
    host = (parsed.netloc or "").lower().lstrip("www.")
    path = (parsed.path or "").lower()

    if "github.com" in host:
        return "GitHub"
    if "linkedin.com" in host:
        return "LinkedIn"
    if (
        host.startswith("docs.")
        or any(marker in host for marker in DOCS_HOST_MARKERS)
        or "/docs" in path
        or path.endswith(".pdf")
    ):
        return "Docs"
    return "Portfolio"


def probe_url_reachability(url: str, timeout: float = 2.0) -> Dict[str, Any]:
    """Safely check URL reachability via HTTP HEAD (with GET fallback on 405)."""
    headers = {"User-Agent": "AI-Resume-Analyzer-LinkValidator/1.0"}

    def _request(method: str) -> Dict[str, Any]:
        req = Request(url, headers=headers, method=method)
        with urlopen(req, timeout=timeout) as resp:
            status_code = getattr(resp, "status", None) or resp.getcode() or 200
            return {
                "reachable": 200 <= int(status_code) < 400,
                "status_code": int(status_code),
                "error": None,
            }

    try:
        return _request("HEAD")
    except HTTPError as exc:
        if exc.code == 405:
            try:
                return _request("GET")
            except HTTPError as get_exc:
                return {
                    "reachable": False,
                    "status_code": int(get_exc.code),
                    "error": f"HTTP {get_exc.code}",
                }
            except (URLError, TimeoutError, OSError) as get_exc:
                return {
                    "reachable": False,
                    "status_code": None,
                    "error": str(get_exc),
                }
        return {
            "reachable": False,
            "status_code": int(exc.code),
            "error": f"HTTP {exc.code}",
        }
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        return {
            "reachable": False,
            "status_code": None,
            "error": str(exc),
        }


def _inspect_syntax_and_signals(url_str: str) -> Dict[str, Any]:
    """Inspect a candidate URL offline for syntax validity, placeholders, and signals."""
    lower = url_str.lower()
    category = classify_link(url_str)

    if lower.startswith("htp://") or re.match(r"^https?:/[^/]", lower):
        return {
            "url": url_str,
            "normalized_url": url_str,
            "category": category,
            "status": "invalid",
            "is_project_repo": False,
            "issue": f"Malformed URL scheme in '{url_str}'.",
            "example": "https://github.com/[your-username]",
        }

    normalized = url_str if re.match(r"^https?://", lower) else f"https://{url_str}"
    parsed = urlparse(normalized)
    host = (parsed.netloc or "").lower().lstrip("www.")
    path = parsed.path or ""
    segs = [seg for seg in path.split("/") if seg]

    if not host or "." not in host or host in PLACEHOLDER_HOSTS:
        return {
            "url": url_str,
            "normalized_url": normalized,
            "category": category,
            "status": "warning" if host in PLACEHOLDER_HOSTS else "invalid",
            "is_project_repo": False,
            "issue": f"Placeholder or invalid host domain in '{url_str}'.",
            "example": "https://[your-portfolio-domain]",
        }

    if category == "GitHub":
        is_repo = False
        if "//" in path:
            return {
                "url": url_str,
                "normalized_url": normalized,
                "category": category,
                "status": "invalid",
                "is_project_repo": False,
                "issue": f"Malformed double slash in GitHub URL '{url_str}'.",
                "example": "https://github.com/[your-username]",
            }
        if not segs:
            return {
                "url": url_str,
                "normalized_url": normalized,
                "category": category,
                "status": "invalid",
                "is_project_repo": False,
                "issue": f"Incomplete GitHub link '{url_str}' (missing username).",
                "example": "https://github.com/[your-username]",
            }
        handle = segs[0]
        if handle.lower() in PLACEHOLDER_HANDLES or "<" in handle or ">" in handle or "[" in handle:
            return {
                "url": url_str,
                "normalized_url": normalized,
                "category": category,
                "status": "warning",
                "is_project_repo": False,
                "issue": f"Placeholder GitHub username detected in '{url_str}'.",
                "example": "https://github.com/[your-actual-username]",
            }
        if not re.match(r"^[A-Za-z0-9](?:[A-Za-z0-9\-]{0,37}[A-Za-z0-9])?$", handle):
            return {
                "url": url_str,
                "normalized_url": normalized,
                "category": category,
                "status": "invalid",
                "is_project_repo": False,
                "issue": f"Invalid GitHub username format '{handle}' in '{url_str}'.",
                "example": "https://github.com/[your-username]",
            }
        if len(segs) >= 2 and segs[1].lower() not in ("repositories", "stars", "followers"):
            is_repo = True
        return {
            "url": url_str,
            "normalized_url": normalized,
            "category": category,
            "status": "valid",
            "is_project_repo": is_repo,
            "issue": None,
            "example": "",
        }

    if category == "LinkedIn":
        if len(segs) < 2 or segs[0].lower() not in ("in", "pub", "company"):
            return {
                "url": url_str,
                "normalized_url": normalized,
                "category": category,
                "status": "invalid",
                "is_project_repo": False,
                "issue": f"Incomplete LinkedIn URL '{url_str}' (expected linkedin.com/in/<handle>).",
                "example": "https://linkedin.com/in/[your-handle]",
            }
        handle = segs[1]
        if handle.lower() in PLACEHOLDER_HANDLES or "<" in handle or ">" in handle or "[" in handle:
            return {
                "url": url_str,
                "normalized_url": normalized,
                "category": category,
                "status": "warning",
                "is_project_repo": False,
                "issue": f"Placeholder LinkedIn handle detected in '{url_str}'.",
                "example": "https://linkedin.com/in/[your-actual-handle]",
            }
        if len(handle) < 3:
            return {
                "url": url_str,
                "normalized_url": normalized,
                "category": category,
                "status": "warning",
                "is_project_repo": False,
                "issue": f"Unusually short LinkedIn profile slug in '{url_str}'.",
                "example": "https://linkedin.com/in/[your-handle]",
            }
        return {
            "url": url_str,
            "normalized_url": normalized,
            "category": category,
            "status": "valid",
            "is_project_repo": False,
            "issue": None,
            "example": "",
        }

    # Docs or Portfolio URLs
    if segs and (segs[0].lower() in PLACEHOLDER_HANDLES or "<" in segs[0] or ">" in segs[0]):
        return {
            "url": url_str,
            "normalized_url": normalized,
            "category": category,
            "status": "warning",
            "is_project_repo": False,
            "issue": f"Placeholder profile slug detected in '{url_str}'.",
            "example": "https://[your-site-or-docs-link]",
        }

    return {
        "url": url_str,
        "normalized_url": normalized,
        "category": category,
        "status": "valid",
        "is_project_repo": False,
        "issue": None,
        "example": "",
    }


def validate_portfolio(
    resume_text: Optional[str],
    check_reachability: bool = False,
    timeout: float = 2.0,
    http_probe: Optional[HttpProbeFn] = None,
) -> Dict[str, Any]:
    """Extract, classify, validate, and score portfolio/GitHub/LinkedIn/Docs links."""
    raw = (resume_text or "").strip()
    empty_categories = {"GitHub": 0, "LinkedIn": 0, "Portfolio": 0, "Docs": 0}
    if not raw:
        return {
            "completeness_score": 0,
            "rating": "No Portfolio Links",
            "total_links": 0,
            "valid_count": 0,
            "flagged_count": 0,
            "categories": empty_categories,
            "has_github": False,
            "has_github_repo": False,
            "has_linkedin": False,
            "has_portfolio_or_docs": False,
            "links": [],
            "feedback": [],
        }

    candidates = URL_EXTRACT_RE.findall(raw)
    seen: Set[str] = set()
    links: List[Dict[str, Any]] = []
    feedback: List[Dict[str, str]] = []
    probe_fn = http_probe or probe_url_reachability
    should_probe = check_reachability or (http_probe is not None)

    for token in candidates:
        cleaned = token.strip().rstrip(".,;:")
        key = cleaned.lower()
        if not cleaned or key in seen:
            continue
        seen.add(key)

        entry = _inspect_syntax_and_signals(cleaned)
        entry["reachable"] = None
        entry["http_status"] = None
        entry["signal_notes"] = []

        if entry["status"] == "valid" and should_probe:
            probe_res = probe_fn(entry["normalized_url"], timeout)
            reachable = bool(probe_res.get("reachable", False))
            status_code = probe_res.get("status_code")
            probe_error = probe_res.get("error")
            entry["reachable"] = reachable
            entry["http_status"] = status_code

            if not reachable:
                entry["status"] = "broken" if status_code and status_code >= 400 else "unreachable"
                detail = f"HTTP {status_code}" if status_code else (probe_error or "connection failed")
                entry["issue"] = f"Link '{cleaned}' could not be reached ({detail})."
                entry["example"] = f"[{entry['category']} link checked: verify URL works in a browser]"
            else:
                if probe_res.get("has_readme"):
                    entry["signal_notes"].append("README detected")
                if probe_res.get("repo_count"):
                    entry["signal_notes"].append(f"{probe_res['repo_count']} repositories")

        if entry["issue"]:
            feedback.append({
                "tip": entry["issue"],
                "example": entry["example"],
            })

        links.append(entry)

    categories = {"GitHub": 0, "LinkedIn": 0, "Portfolio": 0, "Docs": 0}
    for link in links:
        categories[link["category"]] = categories.get(link["category"], 0) + 1

    valid_links = [l for l in links if l["status"] == "valid"]
    flagged_links = [l for l in links if l["status"] != "valid"]

    has_github = any(l["category"] == "GitHub" for l in valid_links)
    has_github_repo = any(l["category"] == "GitHub" and l["is_project_repo"] for l in valid_links)
    has_linkedin = any(l["category"] == "LinkedIn" for l in valid_links)
    has_portfolio_or_docs = any(l["category"] in ("Portfolio", "Docs") for l in valid_links)

    if not links:
        score = 0
        rating = "No Portfolio Links"
    else:
        score = 0
        if has_github:
            score += 25
        if has_github_repo:
            score += 10
        if has_linkedin:
            score += 25
        if has_portfolio_or_docs:
            score += 20
        health_points = max(0, 20 - len(flagged_links) * 10)
        score = min(100, score + health_points)

        if score >= 80 and not flagged_links:
            rating = "Strong Portfolio Signal"
        elif score >= 45:
            rating = "Moderate Signal"
        else:
            rating = "Needs Link Improvements"

    return {
        "completeness_score": score,
        "rating": rating,
        "total_links": len(links),
        "valid_count": len(valid_links),
        "flagged_count": len(flagged_links),
        "categories": categories,
        "has_github": has_github,
        "has_github_repo": has_github_repo,
        "has_linkedin": has_linkedin,
        "has_portfolio_or_docs": has_portfolio_or_docs,
        "links": links,
        "feedback": feedback,
    }
