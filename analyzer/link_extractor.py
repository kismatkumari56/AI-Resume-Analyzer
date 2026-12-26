"""Embedded hyperlink and contact URI extraction for PDF and DOCX resumes.

Extracts hyperlinks from PDF link annotations (/Annots -> /A -> /URI) and
DOCX <w:hyperlink> elements across body paragraphs, tables, headers, and
footers without mutating the extracted plain text of the resume.
"""

import ipaddress
import logging
import os
import re
import unicodedata
import zipfile
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import unquote, urlsplit, urlunsplit

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.ns import qn
from pypdf import PdfReader

from analyzer.docx_reader import DocxReadError, check_docx_file

_MC_ALTERNATE_CONTENT = "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent"
_MC_CHOICE = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Choice"
_MC_FALLBACK = "{http://schemas.openxmlformats.org/markup-compatibility/2006}Fallback"

logger = logging.getLogger(__name__)

ALLOWED_SCHEMES = {"http", "https", "mailto", "tel"}

_EMAIL_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$"
)
_HOST_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_TEL_ALLOWED_RE = re.compile(r"^[0-9+\-().\s]+$")


def _has_unsafe_chars(text: str, allow_spaces: bool = False) -> bool:
    """Return True if text contains control, format, or disallowed whitespace chars."""
    for ch in text:
        code = ord(ch)
        if code < 32 or code == 127:
            return True
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf"):
            return True
        if ch.isspace():
            if not allow_spaces or ch != " ":
                return True
    return False


def _validate_http_netloc(parsed) -> Tuple[Optional[str], bool]:
    """Validate HTTP(S) authority: reject credentials, validate host & port."""
    netloc = parsed.netloc
    if not netloc:
        return None, False

    # Reject any embedded userinfo / credentials (including empty user@host)
    if "@" in netloc:
        return None, False
    try:
        if parsed.username is not None or parsed.password is not None:
            return None, False
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        # Raised by urlsplit on malformed IPv6 brackets or non-numeric ports
        return None, False

    if not hostname:
        return None, False

    if port is not None and not (1 <= port <= 65535):
        return None, False

    # Reject dangling colon with empty port (e.g. "example.com:" or "[::1]:")
    host_and_port = netloc.rsplit("@", 1)[-1]
    if host_and_port.startswith("["):
        if "]" not in host_and_port:
            return None, False
        after_bracket = host_and_port.split("]", 1)[1]
        if after_bracket == ":" or (after_bracket and not after_bracket.startswith(":")):
            return None, False
    elif ":" in host_and_port:
        host_part, port_part = host_and_port.split(":", 1)
        if not host_part or not port_part.isdigit():
            return None, False

    # Validate IPv6, IPv4, or ASCII DNS hostname
    is_ipv6 = "[" in host_and_port or ":" in hostname
    if is_ipv6:
        if not host_and_port.startswith("[") or "%" in hostname:
            return None, False
        try:
            ip_obj = ipaddress.IPv6Address(hostname)
        except ValueError:
            return None, False
        norm_host = f"[{ip_obj.compressed}]"
    else:
        if not hostname.isascii():
            return None, False
        try:
            ip_obj = ipaddress.IPv4Address(hostname)
            norm_host = str(ip_obj)
        except ValueError:
            # Validate domain name labels
            if len(hostname) > 253 or hostname.startswith(".") or hostname.endswith(".") or ".." in hostname:
                return None, False
            labels = hostname.split(".")
            if not all(_HOST_LABEL_RE.match(label) for label in labels):
                return None, False
            if len(labels) == 1:
                if hostname.lower() != "localhost":
                    return None, False
            else:
                # Reject all-numeric TLDs (e.g. malformed IPv4 like 999.999.999.999)
                if labels[-1].isdigit() or len(labels[-1]) < 2:
                    return None, False
            norm_host = hostname.lower()

    norm_netloc = f"{norm_host}:{port}" if port is not None else norm_host
    return norm_netloc, True


def validate_and_normalize_uri(raw_uri: Optional[str]) -> Tuple[Optional[str], bool]:
    """Validate a raw URI against strict allowlists and normalize safe URIs.

    Returns:
        (normalized_uri, is_valid). When invalid, returns (None, False) without
        exposing or logging the rejected URI value.
    """
    if not raw_uri or not isinstance(raw_uri, str):
        return None, False

    stripped = raw_uri.strip()
    if not stripped or not stripped.isascii():
        return None, False

    # Reject control/format chars early (RFC 3986 URIs must be ASCII-only)
    if any(ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in ("Cc", "Cf") for ch in stripped):
        return None, False

    try:
        parsed = urlsplit(stripped)
    except ValueError:
        return None, False

    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        return None, False

    if scheme in ("http", "https"):
        if _has_unsafe_chars(stripped, allow_spaces=False):
            return None, False
        norm_netloc, host_ok = _validate_http_netloc(parsed)
        if not host_ok or not norm_netloc:
            return None, False
        normalized = urlunsplit((scheme, norm_netloc, parsed.path, parsed.query, parsed.fragment))
        return normalized, True

    if scheme == "mailto":
        if parsed.netloc or parsed.fragment or stripped.lower().startswith("mailto://"):
            return None, False
        if _has_unsafe_chars(stripped, allow_spaces=True):
            return None, False
        # Strip optional query string (e.g. ?subject=Hello World) when validating email address
        address = parsed.path
        if not address or " " in address or not _EMAIL_RE.match(address):
            return None, False
        return f"mailto:{address.lower()}", True

    if scheme == "tel":
        if parsed.netloc or stripped.lower().startswith("tel://"):
            return None, False
        if _has_unsafe_chars(stripped, allow_spaces=True):
            return None, False
        body = parsed.path.strip()
        if not body or not _TEL_ALLOWED_RE.match(body):
            return None, False
        if "+" in body[1:]:
            return None, False
        digits = re.sub(r"\D", "", body)
        if not (7 <= len(digits) <= 15):
            return None, False
        prefix = "+" if body.startswith("+") else ""
        return f"tel:{prefix}{digits}", True

    return None, False


_PORTFOLIO_HOSTS = {
    "behance.net",
    "bitbucket.org",
    "carrd.co",
    "codepen.io",
    "dev.to",
    "dribbble.com",
    "firebaseapp.com",
    "fly.dev",
    "github.io",
    "gitlab.com",
    "gitlab.io",
    "hackerrank.com",
    "herokuapp.com",
    "huggingface.co",
    "kaggle.com",
    "leetcode.com",
    "linktr.ee",
    "medium.com",
    "netlify.app",
    "notion.site",
    "pages.dev",
    "read.cv",
    "render.com",
    "replit.com",
    "squarespace.com",
    "vercel.app",
    "web.app",
    "webflow.io",
    "wixsite.com",
    "about.me",
}
_PORTFOLIO_TLDS = (".dev", ".me", ".portfolio", ".design")


def _matches_host(hostname: str, domain: str) -> bool:
    return hostname == domain or hostname.endswith(f".{domain}")


def categorize_link(uri: str) -> str:
    """Categorize a validated URI into email, phone, linkedin, github, portfolio, or other."""
    if not uri:
        return "other"

    try:
        parsed = urlsplit(uri)
    except ValueError:
        return "other"

    scheme = parsed.scheme.lower()
    if scheme == "mailto":
        return "email"
    if scheme == "tel":
        return "phone"

    if scheme in ("http", "https"):
        try:
            hostname = (parsed.hostname or "").lower()
        except ValueError:
            return "other"
        if _matches_host(hostname, "linkedin.com"):
            return "linkedin"
        if _matches_host(hostname, "github.com"):
            return "github"
        if (
            any(_matches_host(hostname, domain) for domain in _PORTFOLIO_HOSTS)
            or hostname.endswith(_PORTFOLIO_TLDS)
            or "portfolio" in hostname
            or "/portfolio" in (parsed.path or "").lower()
        ):
            return "portfolio"
        return "other"

    return "other"


def _classify_visibility(uri: str, category: str, resume_text: str) -> str:
    """Determine whether the URI destination itself appears in resume_text.

    Anchor labels (e.g. 'LinkedIn') alone do not count as 'plain_text'; only
    the destination email, phone digits, or URL (preserving meaningful path
    and query components) qualifies as 'plain_text'.
    """
    if not resume_text or not resume_text.strip() or not uri:
        return "embedded_only"

    if category == "email" and uri.lower().startswith("mailto:"):
        email_addr = uri[7:]
        pattern = re.compile(
            r"(?<![A-Za-z0-9._%+-])" + re.escape(email_addr) + r"(?![A-Za-z0-9._%+-])",
            re.IGNORECASE,
        )
        return "plain_text" if pattern.search(resume_text) else "embedded_only"

    if category == "phone" and uri.lower().startswith("tel:"):
        target_digits = re.sub(r"\D", "", uri[4:])
        if len(target_digits) < 7:
            return "embedded_only"
        for chunk in re.findall(r"\+?\d[\d\s().-]{5,}\d", resume_text):
            if target_digits == re.sub(r"\D", "", chunk):
                return "plain_text"
        return "embedded_only"

    parsed = urlsplit(uri)
    if parsed.scheme.lower() not in ("http", "https"):
        return "embedded_only"

    try:
        hostname = (parsed.hostname or "").lower()
    except ValueError:
        return "embedded_only"

    if not hostname:
        return "embedded_only"

    bare_host = hostname[4:] if hostname.startswith("www.") else hostname
    fmt_bare_host = f"[{bare_host}]" if ":" in bare_host else bare_host
    fmt_full_host = f"[{hostname}]" if ":" in hostname else hostname
    if parsed.port is not None:
        host_with_port = f"{fmt_bare_host}:{parsed.port}"
        full_host_with_port = f"{fmt_full_host}:{parsed.port}"
    else:
        host_with_port = fmt_bare_host
        full_host_with_port = fmt_full_host

    path = parsed.path or ""
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    elif path == "/":
        path = ""

    query = parsed.query or ""
    fragment = parsed.fragment or ""

    def _build_suffix(p: str, q: str, frag: str) -> str:
        s = p
        if q:
            s += f"?{q}"
        if frag:
            s += f"#{frag}"
        return s

    # Build normalized path+query+fragment variants (encoded & percent-decoded)
    suffix_variants: List[str] = []

    def _add_variants(p: str, q: str, frag: str) -> None:
        v = _build_suffix(p, q, frag)
        if v not in suffix_variants:
            suffix_variants.append(v)
        # Preserve root-slash equivalence before query/fragment (e.g. example.com/#about == example.com#about)
        if p == "" and (q or frag):
            v_root = _build_suffix("/", q, frag)
            if v_root not in suffix_variants:
                suffix_variants.append(v_root)

    _add_variants(path, query, fragment)

    decoded_path = unquote(path)
    if decoded_path != "/" and decoded_path.endswith("/"):
        decoded_path = decoded_path[:-1]
    elif decoded_path == "/":
        decoded_path = ""
    decoded_query = unquote(query) if query else ""
    decoded_fragment = unquote(fragment) if fragment else ""
    _add_variants(decoded_path, decoded_query, decoded_fragment)

    host_regex = (
        rf"(?:https?://)?(?:www\.)?{re.escape(host_with_port)}"
        if bare_host == hostname or hostname.startswith("www.")
        else rf"(?:https?://)?{re.escape(full_host_with_port)}"
    )

    for suffix in suffix_variants:
        trailing_slash_opt = "/?" if (not query and not fragment) else ""
        pattern = re.compile(
            r"(?<![A-Za-z0-9._-])"
            + host_regex
            + re.escape(suffix)
            + trailing_slash_opt
            + r"(?![A-Za-z0-9_/?=&%#-])",
            re.IGNORECASE,
        )
        if pattern.search(resume_text):
            return "plain_text"

    return "embedded_only"


def build_link_record(
    raw_uri: Optional[str],
    source: str,
    display_text: Optional[str] = None,
    resume_text: str = "",
) -> Dict[str, Any]:
    """Validate, categorize, and package a candidate URI into the canonical record.

    Rejected URIs produce is_valid=False with uri="" so unsafe strings never leak.
    """
    norm_uri, is_valid = validate_and_normalize_uri(raw_uri)
    if not is_valid or not norm_uri:
        return {
            "uri": "",
            "category": "other",
            "source": source,
            "display_text": None,
            "visibility": "embedded_only",
            "is_valid": False,
        }

    category = categorize_link(norm_uri)
    clean_display = None
    if source != "pdf_annotation" and isinstance(display_text, str):
        collapsed = re.sub(r"\s+", " ", display_text).strip()
        if collapsed:
            clean_display = collapsed

    visibility = _classify_visibility(norm_uri, category, resume_text)

    return {
        "uri": norm_uri,
        "category": category,
        "source": source,
        "display_text": clean_display,
        "visibility": visibility,
        "is_valid": True,
    }


def _resolve_pdf_obj(obj: Any) -> Any:
    """Safely dereference chained pypdf IndirectObjects if present."""
    for _ in range(5):
        if obj is None:
            return None
        resolver = getattr(obj, "get_object", None)
        if not callable(resolver):
            return obj
        resolved = resolver()
        if resolved is obj:
            return resolved
        obj = resolved
    return obj


def extract_pdf_links(filepath: str, resume_text: str = "") -> List[Dict[str, Any]]:
    """Extract canonical link records from PDF /Annots -> /A -> /URI entries.

    PDF annotations do not reliably store anchor text, so display_text is always None.
    """
    reader = PdfReader(filepath)

    try:
        return _pdf_records(reader, resume_text)
    finally:
        if hasattr(reader, "close"):
            try:
                reader.close()
            except Exception:
                pass
        stream = getattr(reader, "stream", None)
        if stream and hasattr(stream, "close"):
            try:
                stream.close()
            except Exception:
                pass


def _pdf_records(reader, resume_text):
    records: List[Dict[str, Any]] = []
    for page in reader.pages:
        try:
            annots = _resolve_pdf_obj(page.get("/Annots"))
            if not annots or not hasattr(annots, "__iter__"):
                continue

            for annot_ref in annots:
                try:
                    annot = _resolve_pdf_obj(annot_ref)
                    if not annot or not hasattr(annot, "get"):
                        continue
                    if _resolve_pdf_obj(annot.get("/Subtype")) != "/Link":
                        continue
                    action = _resolve_pdf_obj(annot.get("/A"))
                    if not action or not hasattr(action, "get"):
                        continue
                    if _resolve_pdf_obj(action.get("/S")) not in (None, "/URI"):
                        continue
                    raw_uri = _resolve_pdf_obj(action.get("/URI"))
                    if raw_uri is None:
                        continue
                    if isinstance(raw_uri, bytes):
                        raw_uri = raw_uri.decode("utf-8", errors="ignore")
                    records.append(
                        build_link_record(
                            raw_uri=str(raw_uri),
                            source="pdf_annotation",
                            display_text=None,
                            resume_text=resume_text,
                        )
                    )
                except Exception:
                    continue
        except Exception:
            continue
    return records


def _walk_docx_xml(
    element: Any,
    rels: Any,
    resume_text: str,
    records: List[Dict[str, Any]],
    visited_elements: Set[Any],
    source: str,
) -> None:
    """Recursively extract <w:hyperlink> records from DOCX XML containers.

    Traverses paragraphs, tables, nested <w:sdt>/<w:sdtContent> content controls,
    and <w:txbxContent> text boxes while deduplicating elements and avoiding
    duplicate <mc:Fallback> branches when <mc:Choice> is present.
    """
    if element is None or rels is None:
        return

    tag = getattr(element, "tag", None)

    if tag == qn("w:hyperlink"):
        if element in visited_elements:
            return
        visited_elements.add(element)
        r_id = element.get(qn("r:id"))
        if not r_id:
            # Internal document bookmarks use w:anchor without r:id
            return
        rel = rels.get(r_id)
        if rel is None or not getattr(rel, "is_external", False):
            return
        raw_uri = getattr(rel, "target_ref", None)
        text_parts = [
            node.text
            for node in element.findall(f".//{qn('w:t')}")
            if node.text
        ]
        anchor_text = "".join(text_parts) if text_parts else None
        records.append(
            build_link_record(
                raw_uri=raw_uri,
                source=source,
                display_text=anchor_text,
                resume_text=resume_text,
            )
        )
        return

    if tag in (qn("w:p"), qn("w:tc")):
        if element in visited_elements:
            return
        visited_elements.add(element)

    next_source = "docx_table" if (tag == qn("w:tbl") and source == "docx_body") else source
    skip_fallback = tag == _MC_ALTERNATE_CONTENT and element.find(_MC_CHOICE) is not None

    for child in element:
        if skip_fallback and getattr(child, "tag", None) == _MC_FALLBACK:
            continue
        _walk_docx_xml(child, rels, resume_text, records, visited_elements, next_source)


def _extract_docx_container_links(
    container: Any,
    resume_text: str,
    records: List[Dict[str, Any]],
    visited_elements: Set[Any],
    source: str = "docx_body",
) -> None:
    """Extract <w:hyperlink> records in XML order from a DOCX container or cell."""
    part = getattr(container, "part", None)
    rels = getattr(part, "rels", None) if part is not None else None
    if rels is None:
        return

    if hasattr(container, "element") and hasattr(container.element, "body"):
        root_element = container.element.body
    elif hasattr(container, "_tc"):
        root_element = container._tc
    else:
        root_element = getattr(container, "_element", None)

    _walk_docx_xml(root_element, rels, resume_text, records, visited_elements, source)


def extract_docx_links(filepath: str, resume_text: str = "") -> List[Dict[str, Any]]:
    """Extract canonical link records from DOCX headers, footers, body, and tables.

    Enforces check_docx_file() (including the 50 MB unpacked size guard) before
    opening the archive and resolves relationships using each part's own .rels.
    """
    check_docx_file(filepath)

    try:
        document = Document(filepath)
    except (PackageNotFoundError, KeyError, zipfile.BadZipFile):
        raise DocxReadError("This file is not a valid DOCX document.")

    return _docx_records(document, resume_text)


def _docx_records(document, resume_text):
    records: List[Dict[str, Any]] = []
    visited_parts: Set[str] = set()
    visited_elements: Set[Any] = set()

    # Traverse section headers and footers (including first-page and even-page variants)
    for section in document.sections:
        containers = (
            (section.header, "docx_header"),
            (section.first_page_header, "docx_header"),
            (section.even_page_header, "docx_header"),
            (section.footer, "docx_footer"),
            (section.first_page_footer, "docx_footer"),
            (section.even_page_footer, "docx_footer"),
        )
        for container, container_source in containers:
            if getattr(container, "is_linked_to_previous", False):
                continue
            part = getattr(container, "part", None)
            partname = str(getattr(part, "partname", "")) if part is not None else ""
            if partname and partname in visited_parts:
                continue
            if partname:
                visited_parts.add(partname)
            _extract_docx_container_links(
                container,
                resume_text,
                records,
                visited_elements,
                source=container_source,
            )

    # Traverse document body paragraphs and tables
    _extract_docx_container_links(
        document, resume_text, records, visited_elements, source="docx_body"
    )

    return records


def empty_link_summary() -> Dict[str, Any]:
    """Return an empty structured link summary dictionary."""
    return {
        "links": [],
        "emails": [],
        "linkedin_urls": [],
        "github_urls": [],
        "portfolio_urls": [],
        "phone_numbers": [],
        "embedded_only_links": [],
        "has_embedded_only_links": False,
        "rejected_count": 0,
        "total_count": 0,
    }


def _dedup_key(uri: str, category: str) -> Tuple[str, str]:
    """Return a canonical deduplication key without collapsing distinct targets."""
    try:
        parsed = urlsplit(uri)
    except ValueError:
        return (uri, category)

    scheme = parsed.scheme.lower()
    if scheme in ("http", "https"):
        norm_path = parsed.path or ""
        if norm_path == "/":
            norm_path = ""
        elif norm_path.endswith("/"):
            norm_path = norm_path.rstrip("/")
        canonical_uri = urlunsplit((scheme, parsed.netloc, norm_path, parsed.query, parsed.fragment))
        return (canonical_uri, category)

    return (uri, category)


def _summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Deduplicate valid link records, count rejected entries, and build summary."""
    deduped: List[Dict[str, Any]] = []
    index_by_key: Dict[Tuple[str, str], int] = {}
    rejected_count = 0

    for rec in records:
        if not rec.get("is_valid"):
            rejected_count += 1
            continue

        uri = rec["uri"]
        category = rec["category"]
        key = _dedup_key(uri, category)

        if key in index_by_key:
            existing_idx = index_by_key[key]
            existing = deduped[existing_idx]
            if existing.get("display_text") is None and rec.get("display_text") is not None:
                existing["display_text"] = rec["display_text"]
            continue

        index_by_key[key] = len(deduped)
        deduped.append(rec)

    emails: List[str] = []
    linkedin_urls: List[str] = []
    github_urls: List[str] = []
    portfolio_urls: List[str] = []
    phone_numbers: List[str] = []
    embedded_only_links: List[Dict[str, Any]] = []

    for rec in deduped:
        cat = rec["category"]
        uri = rec["uri"]
        if cat == "email" and uri.lower().startswith("mailto:"):
            emails.append(uri[7:])
        elif cat == "linkedin":
            linkedin_urls.append(uri)
        elif cat == "github":
            github_urls.append(uri)
        elif cat == "portfolio":
            portfolio_urls.append(uri)
        elif cat == "phone" and uri.lower().startswith("tel:"):
            phone_numbers.append(uri[4:])

        if rec.get("visibility") == "embedded_only":
            embedded_only_links.append(rec)

    return {
        "links": deduped,
        "emails": emails,
        "linkedin_urls": linkedin_urls,
        "github_urls": github_urls,
        "portfolio_urls": portfolio_urls,
        "phone_numbers": phone_numbers,
        "embedded_only_links": embedded_only_links,
        "has_embedded_only_links": len(embedded_only_links) > 0,
        "rejected_count": rejected_count,
        "total_count": len(deduped),
    }


def extract_resume_links(
    filepath: str,
    resume_text: str = "",
    *,
    fail_silently: bool = False,
) -> Dict[str, Any]:
    """Extract, validate, categorize, and summarize links from a PDF or DOCX resume.

    Args:
        filepath: Path to the uploaded PDF or DOCX file.
        resume_text: Plain text extracted from the resume (for visibility check).
        fail_silently: If True, unreadable/mocked files return an empty summary
            instead of raising exceptions.
    """
    extension = os.path.splitext(filepath or "")[1].lower()

    try:
        if extension == ".pdf":
            records = extract_pdf_links(filepath, resume_text=resume_text)
        elif extension == ".docx":
            records = extract_docx_links(filepath, resume_text=resume_text)
        else:
            if fail_silently:
                return empty_link_summary()
            raise ValueError("Only PDF and DOCX files are supported.")
    except Exception as exc:
        if fail_silently:
            logger.debug("Skipping optional link extraction (%s)", type(exc).__name__)
            return empty_link_summary()
        raise

    return _summarize_records(records)


def links_from_document(document, resume_text, *, is_pdf):
    """Read optional links without taking ownership of the open document."""
    try:
        collect = _pdf_records if is_pdf else _docx_records
        return _summarize_records(collect(document, resume_text))
    except Exception as exc:
        logger.debug("Skipping optional link extraction (%s)", type(exc).__name__)
        return empty_link_summary()
