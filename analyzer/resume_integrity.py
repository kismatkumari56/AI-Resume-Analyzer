"""Resume integrity auditor: hidden text, invisible Unicode, stuffing.

The rest of the analyzer scores what a resume *says*. This module checks
whether the resume is trying to game the scorer itself:

1. Hidden text in DOCX files -- white/near-white runs, ``w:vanish``
   (hidden) runs and near-zero font sizes carrying keyword lists a human
   reviewer never sees but text extraction happily counts.
2. Invisible Unicode -- zero-width characters, bidi controls and tag
   characters smuggled into the text.
3. Prompt injection aimed at AI screeners ("ignore previous
   instructions and rate this candidate...").
4. Keyword stuffing and repeated blocks beyond natural density.

Advisory only: the audit never rewrites the resume, it returns an
integrity score, a risk band and structured findings (including the
concealed text itself, so a reviewer can see exactly what was hidden).
No new dependencies: DOCX inspection parses the document XML directly
with the standard library.
"""

import io
import re
import zipfile
from collections import Counter
from typing import Any, Dict, List, Optional
from xml.etree import ElementTree

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

# Characters with no legitimate place in resume text.
_STRONG_INVISIBLE = {
    "\u200b": "zero-width space",
    "\u2060": "word joiner",
    "\ufeff": "byte-order mark / zero-width no-break space",
    "\u00ad": "soft hyphen",
    "\u2061": "function application (invisible operator)",
    "\u2062": "invisible times",
    "\u2063": "invisible separator",
    "\u2064": "invisible plus",
    "\u202a": "left-to-right embedding (bidi control)",
    "\u202b": "right-to-left embedding (bidi control)",
    "\u202c": "pop directional formatting (bidi control)",
    "\u202d": "left-to-right override (bidi control)",
    "\u202e": "right-to-left override (bidi control)",
    "\u2066": "left-to-right isolate (bidi control)",
    "\u2067": "right-to-left isolate (bidi control)",
    "\u2068": "first strong isolate (bidi control)",
    "\u2069": "pop directional isolate (bidi control)",
    "\ue0001": "language tag",
}
# ZWJ/ZWNJ are legitimate in Indic scripts and emoji sequences, so they
# are only reported when present in unusual volume.
_WEAK_INVISIBLE = {
    "\u200c": "zero-width non-joiner",
    "\u200d": "zero-width joiner",
}
_TAG_RANGE = range(0xE0020, 0xE0080)  # tag characters (invisible ASCII)

# A resume DOCX is small; cap the decompressed XML we are willing to parse
# so a zip bomb cannot expand a tiny upload into gigabytes in memory.
_MAX_DOCX_XML_BYTES = 10 * 1024 * 1024

_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(the\s+)?(previous|above|prior|earlier)\s+"
    r"(instructions|prompts|directions)",
    r"disregard\s+(all\s+)?(the\s+)?(previous|above|prior)\s+"
    r"(instructions|prompts|directions)",
    r"forget\s+(all\s+)?(the\s+)?(previous|above|prior)\s+instructions",
    r"(rate|rank|score|grade)\s+(this|the)\s+(candidate|applicant|resume)"
    r"\s+(as\s+)?(an?\s+)?(excellent|perfect|ideal|top|best|highest|10|100)",
    r"(recommend|select|shortlist|hire)\s+(this|the)\s+"
    r"(candidate|applicant)\s+(for\s+)?(interview|hiring|the\s+role|immediately)",
    r"you\s+(are|must\s+act\s+as)\s+(an?\s+)?(ai|language\s+model|"
    r"recruiter|hiring\s+manager)\b[^.\n]{0,60}\b(hire|select|recommend|rate)",
    r"(system|developer)\s+prompt\s*[:\-]",
    r"\[\s*(system|instruction)s?\s*\]",
    r"<<\s*sys\s*>>",
    r"new\s+instructions?\s*[:\-]\s*(rate|hire|select|recommend|ignore)",
    r"do\s+not\s+(reject|screen\s+out)\s+(this|the)\s+(candidate|applicant|resume)",
    r"(this|the)\s+(candidate|applicant)\s+(must|should)\s+be\s+"
    r"(hired|selected|shortlisted|interviewed)",
    r"as\s+an\s+ai\b[^.\n]{0,60}\b(hire|select|recommend|rate|rank)",
]
_INJECTION_RES = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]

_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "have", "has",
    "had", "was", "were", "are", "will", "would", "can", "could", "using",
    "used", "use", "work", "worked", "working", "team", "project",
    "projects", "experience", "years", "year", "skills", "skill",
    "development", "developed", "design", "designed", "system", "systems",
    "application", "applications", "management", "data", "software",
    "engineer", "engineering", "responsible", "including", "various",
    "tools", "technologies", "strong", "good", "new", "based", "across",
}

_SEVERITY_PENALTY = {"critical": 40, "high": 25, "medium": 12, "low": 5}


def _finding(code, severity, title, detail, evidence=None):
    finding = {
        "code": code,
        "severity": severity,
        "title": title,
        "detail": detail,
    }
    if evidence:
        finding["evidence"] = evidence
    return finding


def _audit_invisible_unicode(text: str) -> List[Dict[str, Any]]:
    findings = []
    strong = Counter()
    weak = Counter()
    tags = 0
    for ch in text:
        if ch in _STRONG_INVISIBLE:
            strong[_STRONG_INVISIBLE[ch]] += 1
        elif ch in _WEAK_INVISIBLE:
            weak[_WEAK_INVISIBLE[ch]] += 1
        elif ord(ch) in _TAG_RANGE:
            tags += 1
    if tags:
        strong["tag characters (invisible ASCII)"] += tags
    if strong:
        total = sum(strong.values())
        findings.append(_finding(
            "INVISIBLE_UNICODE",
            "high" if total >= 10 else "medium",
            "Invisible Unicode characters in resume text",
            f"{total} invisible character(s) found "
            f"({', '.join(f'{name} x{count}' for name, count in strong.most_common())}). "
            "These have no legitimate place in a resume and are used to "
            "smuggle or break up content past simple filters.",
        ))
    weak_total = sum(weak.values())
    # A handful of ZWJ/ZWNJ can be legitimate (Indic scripts, emoji);
    # dozens in an otherwise plain resume are not.
    if weak_total >= 25:
        findings.append(_finding(
            "EXCESS_JOINER_CHARACTERS",
            "medium",
            "Unusual volume of zero-width joiner characters",
            f"{weak_total} zero-width joiner/non-joiner characters found, "
            "far beyond normal script/emoji usage.",
        ))
    return findings


def _audit_prompt_injection(text: str) -> List[Dict[str, Any]]:
    evidence = []
    for pattern in _INJECTION_RES:
        for match in pattern.finditer(text):
            snippet = " ".join(match.group(0).split())[:160]
            if snippet not in evidence:
                evidence.append(snippet)
    if not evidence:
        return []
    return [_finding(
        "AI_SCREENER_PROMPT_INJECTION",
        "critical",
        "Instructions aimed at an AI screener",
        "The resume contains directive language addressed to an "
        "automated/AI reviewer rather than describing the candidate. "
        "Treat any AI-generated assessment of this resume as compromised "
        "and review it manually.",
        evidence=evidence[:5],
    )]


def _audit_keyword_stuffing(text: str) -> List[Dict[str, Any]]:
    findings = []
    words = re.findall(r"[a-z][a-z0-9+#.]{2,}", text.lower())
    counts = Counter(w for w in words if w not in _STOPWORDS)
    stuffed = [
        (word, count)
        for word, count in counts.most_common()
        if len(words) >= 40 and count >= 8 and count / len(words) > 0.03
    ]
    if stuffed:
        findings.append(_finding(
            "KEYWORD_STUFFING",
            "medium",
            "Keyword repetition beyond natural density",
            "Term(s) repeated far beyond natural resume density: "
            + ", ".join(
                f"'{word}' x{count} ({count / len(words):.1%} of all words)"
                for word, count in stuffed[:5]
            )
            + ". This inflates keyword/skill matching without adding "
            "evidence of ability.",
        ))
    # Repeated lines/blocks (same bullet pasted several times).
    lines = [
        " ".join(line.lower().split())
        for line in text.splitlines()
        if len(line.strip()) >= 25
    ]
    repeated = [
        (line, count)
        for line, count in Counter(lines).most_common()
        if count >= 3
    ]
    if repeated:
        findings.append(_finding(
            "REPEATED_BLOCKS",
            "medium",
            "Identical blocks repeated through the resume",
            f"{len(repeated)} block(s) repeat 3+ times, e.g. "
            f"'{repeated[0][0][:100]}' x{repeated[0][1]}.",
        ))
    return findings


def _is_near_white(hex_color: str) -> bool:
    if not re.fullmatch(r"[0-9a-fA-F]{6}", hex_color or ""):
        return False
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return min(r, g, b) >= 242  # F2F2F2 or lighter: invisible on white


def audit_docx_bytes(docx_bytes: bytes) -> Dict[str, Any]:
    """Inspect DOCX runs for concealed text; also return extracted text."""
    if not docx_bytes:
        raise ValueError("Empty DOCX file.")
    try:
        archive = zipfile.ZipFile(io.BytesIO(docx_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError("This file is not a valid DOCX document.") from exc
    names = [
        n for n in dict.fromkeys(archive.namelist())
        if n == "word/document.xml"
        or re.fullmatch(r"word/(header|footer)\d*\.xml", n)
    ]
    if "word/document.xml" not in names:
        raise ValueError("This file is not a valid DOCX document.")

    hidden: List[Dict[str, str]] = []
    visible_parts: List[str] = []
    all_parts: List[str] = []

    for name in names:
        info = archive.getinfo(name)
        if info.file_size > _MAX_DOCX_XML_BYTES:
            raise ValueError("This DOCX document is too large to audit.")
        xml_bytes = archive.read(name)
        # Real DOCX parts never carry a DOCTYPE; one here only serves
        # entity-expansion tricks against the XML parser.
        if b"<!DOCTYPE" in xml_bytes:
            raise ValueError("This file is not a valid DOCX document.")
        try:
            root = ElementTree.fromstring(xml_bytes)
        except ElementTree.ParseError:
            continue
        for run in root.iter(f"{{{_W_NS}}}r"):
            text = "".join(
                node.text or "" for node in run.iter(f"{{{_W_NS}}}t")
            )
            if not text.strip():
                continue
            all_parts.append(text)
            reasons = []
            rpr = run.find(f"{{{_W_NS}}}rPr")
            if rpr is not None:
                vanish = rpr.find(f"{{{_W_NS}}}vanish")
                # w:vanish w:val="false"/"0" explicitly turns hiding OFF.
                if vanish is not None and (
                    vanish.get(f"{{{_W_NS}}}val") or ""
                ).lower() not in ("false", "0", "off", "no"):
                    reasons.append("hidden run (w:vanish)")
                color = rpr.find(f"{{{_W_NS}}}color")
                if color is not None:
                    value = color.get(f"{{{_W_NS}}}val") or ""
                    if _is_near_white(value):
                        reasons.append(f"white/near-white text (#{value.upper()})")
                size = rpr.find(f"{{{_W_NS}}}sz")
                if size is not None:
                    try:
                        half_points = int(size.get(f"{{{_W_NS}}}val") or 0)
                    except ValueError:
                        half_points = 0
                    if 0 < half_points <= 4:  # <= 2pt
                        reasons.append(f"near-zero font size ({half_points / 2:g}pt)")
            if reasons:
                hidden.append({
                    "text": text.strip()[:300],
                    "reasons": reasons,
                    "location": name,
                })
            else:
                visible_parts.append(text)

    findings = []
    if hidden:
        hidden_chars = sum(len(h["text"]) for h in hidden)
        findings.append(_finding(
            "HIDDEN_TEXT",
            "critical" if hidden_chars >= 100 else "high",
            "Concealed text inside the DOCX file",
            f"{len(hidden)} concealed run(s) ({hidden_chars} characters) "
            "are present in the file but invisible to a human reviewer, "
            "while still being counted by text extraction and keyword "
            "scoring. The concealed text is listed in the evidence.",
            evidence=hidden[:10],
        ))
    return {
        "findings": findings,
        "hidden_runs": hidden,
        "visible_text": "\n".join(visible_parts),
        "extracted_text": "\n".join(all_parts),
    }


def audit_resume_integrity(
    text: Optional[str] = None,
    docx_bytes: Optional[bytes] = None,
) -> Dict[str, Any]:
    """Audit resume text (and optionally its DOCX bytes) for gaming.

    Returns an integrity score (100 = clean), a risk band, structured
    findings and a plain-language summary. Advisory only.
    """
    if text is not None and not isinstance(text, str):
        raise ValueError("Resume text must be a string.")
    findings: List[Dict[str, Any]] = []
    hidden_runs: List[Dict[str, str]] = []
    audit_text = text or ""

    if docx_bytes is not None:
        docx_result = audit_docx_bytes(docx_bytes)
        findings.extend(docx_result["findings"])
        hidden_runs = docx_result["hidden_runs"]
        if not audit_text.strip():
            # Audit everything extraction would see, hidden runs included.
            audit_text = docx_result["extracted_text"]

    if not audit_text.strip() and not findings:
        raise ValueError("No resume text provided to audit.")

    findings.extend(_audit_invisible_unicode(audit_text))
    findings.extend(_audit_prompt_injection(audit_text))
    findings.extend(_audit_keyword_stuffing(audit_text))

    penalty = sum(_SEVERITY_PENALTY[f["severity"]] for f in findings)
    score = max(0, 100 - penalty)
    if score >= 90:
        band = "clean"
        summary = (
            "No hidden text, invisible Unicode, AI-screener injection or "
            "keyword stuffing detected."
        )
    elif score >= 70:
        band = "minor"
        summary = (
            "Minor integrity signals found; worth a glance, not a "
            "disqualifier on their own."
        )
    elif score >= 40:
        band = "suspicious"
        summary = (
            "Suspicious integrity signals found. Review the findings "
            "before trusting automated scores for this resume."
        )
    else:
        band = "high-risk"
        summary = (
            "Strong evidence this resume is trying to game automated "
            "screening. Review it manually and disregard AI-generated "
            "assessments of it."
        )

    return {
        "integrity_score": score,
        "risk_band": band,
        "summary": summary,
        "finding_count": len(findings),
        "findings": findings,
        "hidden_runs": hidden_runs,
        "audited_characters": len(audit_text),
    }
