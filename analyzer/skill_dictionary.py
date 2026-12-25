"""Skill dictionary management and dynamic loading.

Manages loading, organizing, validating, and updating skills and categories
from structured JSON files with deduplication and error handling.
"""

import json
import logging
import os
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Terms that are common English words or letters requiring contextual matching
AMBIGUOUS_TERMS = {
    "c", "r", "go", "node", "express", "swift", "oracle", "excel", "rest",
}

# Framework names preventing the alias "js" from incorrectly matching
JS_FRAMEWORK_WORDS = ["node", "react", "vue", "express", "next", "angular"]

_SPACE = r"[^\S\n]"

_BEFORE_AMBIGUOUS = (
    r"(?:^|[,;:|/•·●▪*(\[–-]|\b(?:in|of|with|use|uses|using|and|or)\b|&)"
    + _SPACE + r"*"
)
_AFTER_AMBIGUOUS = (
    r"(?=" + _SPACE + r"*(?:$|[,;:|/•·●▪)\]]|\.(?:\s|$))"
    r"|" + _SPACE + r"+(?:and|or|&)" + _SPACE + r")"
)


def _term_to_regex(term: str) -> str:
    """Turn a skill name or alias into a regex pattern."""
    parts = re.split(r"[\s-]+", term.lower().strip())
    return r"[\s\-]+".join(re.escape(part) for part in parts)


def _compile_term(term: str) -> re.Pattern:
    """Build the compiled regex for a single skill name or alias."""
    body = _term_to_regex(term)

    if term.lower() in AMBIGUOUS_TERMS:
        return re.compile(
            _BEFORE_AMBIGUOUS + f"(?P<term>{body})" + _AFTER_AMBIGUOUS,
            re.IGNORECASE | re.MULTILINE,
        )

    if term.lower() == "js":
        blockers = "".join(rf"(?<!{word}\s)" for word in JS_FRAMEWORK_WORDS)
        body = blockers + body

    return re.compile(r"(?<![\w.])" + body + r"(?!\w)", re.IGNORECASE)


def compile_skill_patterns(categories: Dict[str, Dict[str, List[str]]]) -> List[Tuple[str, List[re.Pattern]]]:
    """Compile search patterns for all canonical skills and their aliases."""
    patterns = []
    for _group_name, group in categories.items():
        if isinstance(group, dict):
            for skill, aliases in group.items():
                terms = [skill] + (aliases if isinstance(aliases, list) else [])
                compiled = [_compile_term(t) for t in terms if t and str(t).strip()]
                if compiled:
                    patterns.append((skill, compiled))
    return patterns


def iter_skill_mentions(text, skill_patterns):
    """Prefer the longest match at each position, including multiword aliases."""
    matches = []
    for name, patterns in skill_patterns:
        for pattern in patterns:
            for match in pattern.finditer(text):
                start, end = match.span("term") if match.lastgroup else match.span()
                matches.append((start, end, name))

    cursor = 0
    for start, end, name in sorted(matches, key=lambda item: (item[0], -item[1])):
        if start >= cursor:
            yield start, end, name
            cursor = end


def get_default_dictionary_path() -> str:
    """Resolve the default skills dictionary file path."""
    env_path = os.environ.get("SKILLS_DICTIONARY_PATH")
    if env_path:
        return env_path

    # Root project path: <project_root>/data/skills_dictionary.json
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    primary = os.path.join(root_dir, "data", "skills_dictionary.json")
    if os.path.exists(primary):
        return primary

    # Secondary location inside analyzer module directory
    secondary = os.path.join(os.path.dirname(__file__), "skills_dictionary.json")
    if os.path.exists(secondary):
        return secondary

    return primary


def skill_key(term: str) -> str:
    return re.sub(r"[\s-]+", " ", term.strip()).casefold()


def _definitions(group):
    if isinstance(group, dict):
        yield from group.items()
    elif isinstance(group, (list, tuple)):
        for item in group:
            if isinstance(item, str):
                yield item, []
            elif isinstance(item, dict):
                yield item.get("name"), item.get("aliases")


def _aliases(values):
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, (list, tuple, set)):
        return []
    clean = [v.strip() for v in values if isinstance(v, str) and v.strip()]
    return sorted(clean) if isinstance(values, set) else clean


def normalize_skill_dictionary(raw_data: Any) -> Dict[str, Dict[str, List[str]]]:
    """Reserve canonical names first, then assign aliases in declaration order.

    Repeated skills extend the first spelling and category with new aliases.
    """
    groups = raw_data.get("categories", raw_data) if isinstance(raw_data, dict) else None
    if not isinstance(groups, dict):
        return {}

    categories = {}
    destinations = {}
    pending = []
    for category, group in groups.items():
        if not isinstance(category, str) or not category.strip():
            continue
        for name, aliases in _definitions(group):
            if not isinstance(name, str) or not name.strip():
                continue
            key = skill_key(name)
            if key not in destinations:
                destinations[key] = []
                categories.setdefault(category.strip(), {})[name.strip()] = destinations[key]
            pending.append((destinations[key], aliases))

    claimed = set(destinations)
    for destination, aliases in pending:
        for alias in _aliases(aliases):
            key = skill_key(alias)
            if key not in claimed:
                destination.append(alias)
                claimed.add(key)
    return categories


def load_skills_dictionary(
    filepath: Optional[str] = None,
    fallback: Optional[Dict[str, Dict[str, List[str]]]] = None
) -> Dict[str, Dict[str, List[str]]]:
    """Load and normalize skill categories from a JSON file safely.

    Handles missing files, unreadable files, and malformed JSON by falling back
    to the provided fallback dictionary without throwing uncaught exceptions.
    """
    target_path = filepath or get_default_dictionary_path()

    if not os.path.exists(target_path):
        logger.warning("Skills dictionary file not found: %s. Using fallback.", target_path)
        return normalize_skill_dictionary(fallback) if fallback else {}

    try:
        with open(target_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as err:
        logger.error("Failed to load skills dictionary from %s (%s). Using fallback.", target_path, err)
        return normalize_skill_dictionary(fallback) if fallback else {}

    normalized = normalize_skill_dictionary(raw_data)
    if not normalized and fallback:
        logger.warning("Loaded dictionary from %s was empty. Using fallback.", target_path)
        return normalize_skill_dictionary(fallback)

    return normalized


def save_skills_dictionary(
    categories: Dict[str, Dict[str, List[str]]],
    filepath: Optional[str] = None
) -> bool:
    """Save normalized skill categories into a structured JSON file."""
    target_path = filepath or get_default_dictionary_path()
    try:
        os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)
        with open(target_path, "w", encoding="utf-8") as f:
            json.dump(categories, f, indent=2, ensure_ascii=False)
        return True
    except OSError as err:
        logger.error("Failed to save skills dictionary to %s: %s", target_path, err)
        return False


def get_all_skills_flat(categories: Dict[str, Dict[str, List[str]]]) -> List[str]:
    """Return flat list of all canonical skills in the order defined."""
    return [
        skill
        for group in categories.values()
        for skill in group
    ]


class SkillDictionaryManager:
    """Manages skill dictionary state with dynamic loading and caching."""

    def __init__(
        self,
        filepath: Optional[str] = None,
        fallback: Optional[Dict[str, Dict[str, List[str]]]] = None,
        categories: Optional[Dict[str, Dict[str, List[str]]]] = None,
        auto_reload: bool = True
    ):
        self.filepath = filepath
        self.fallback = fallback or {}
        self.auto_reload = auto_reload

        self._cached_categories = {}
        self._cached_skills = []
        self._cached_patterns = []
        self.aliases = {}
        if categories is not None or (not filepath and fallback):
            self._install(normalize_skill_dictionary(categories if categories is not None else fallback))
        else:
            self.filepath = filepath or get_default_dictionary_path()
            self.reload()

    def _signature(self):
        if self.filepath:
            try:
                stat = os.stat(self.filepath)
                return self.filepath, stat.st_mtime_ns, stat.st_size
            except OSError:
                pass
        return None

    def _install(self, categories):
        patterns = compile_skill_patterns(categories)
        skills = get_all_skills_flat(categories)
        aliases = {
            alias.casefold(): name
            for group in categories.values()
            for name, terms in group.items()
            for alias in terms
        }
        self._index = {
            skill_key(term): name
            for group in categories.values()
            for name, terms in group.items()
            for term in (name, *terms)
        }

        # Preserve references held by legacy imports of SKILLS and SKILL_CATEGORIES.
        self._cached_categories.clear()
        self._cached_categories.update(categories)
        self._cached_skills[:] = skills
        self._cached_patterns[:] = patterns
        self.aliases.clear()
        self.aliases.update(aliases)
        self._last_signature = self._signature()

    def reload(self) -> None:
        """Force a disk refresh, including edits with unchanged size and timestamp."""
        if self.filepath:
            self._install(load_skills_dictionary(self.filepath, fallback=self.fallback))
        else:
            self._install(normalize_skill_dictionary(self._cached_categories))

    def _refresh(self, force=False):
        if force or (self.auto_reload and self._signature() != self._last_signature):
            self.reload()

    def get_categories(self, force_reload: bool = False) -> Dict[str, Dict[str, List[str]]]:
        self._refresh(force_reload)
        return self._cached_categories

    def get_skills(self, force_reload: bool = False) -> List[str]:
        self._refresh(force_reload)
        return self._cached_skills

    def get_patterns(self, force_reload: bool = False) -> List[Tuple[str, List[re.Pattern]]]:
        self._refresh(force_reload)
        return self._cached_patterns

    def resolver(self):
        """Capture one dictionary version for a batch of exact lookups."""
        self._refresh()
        index = self._index

        def resolve(term):
            if not isinstance(term, str):
                return ""
            return index.get(skill_key(term), term.strip())

        return resolve

    def resolve_skill(self, term: str) -> str:
        return self.resolver()(term)

    def extract_skills(
        self,
        resume_text: Optional[str],
        custom_dictionary: Optional[Any] = None
    ) -> List[str]:
        """Extract skills from text dynamically.

        If a custom dictionary (dict or filepath) is provided, it is dynamically
        normalized and compiled for this extraction.
        """
        text = resume_text or ""
        if not text.strip():
            return []

        # If custom dictionary provided, compile dynamically
        if custom_dictionary:
            if isinstance(custom_dictionary, str):
                categories = load_skills_dictionary(custom_dictionary, fallback=self.get_categories())
            else:
                categories = normalize_skill_dictionary(custom_dictionary)
            patterns = compile_skill_patterns(categories)
        else:
            patterns = self.get_patterns()

        found = {name for _, _, name in iter_skill_mentions(text, patterns)}
        return [name for name, _ in patterns if name in found]

    def add_skill(
        self,
        category: str,
        skill_name: str,
        aliases: Optional[List[str]] = None,
        save: bool = False
    ) -> bool:
        """Add a skill to a category, avoiding duplicate entries."""
        if not all(isinstance(v, str) and v.strip() for v in (category, skill_name)):
            return False
        categories = deepcopy(self.get_categories())
        group = categories.setdefault(category.strip(), {})
        existing = self._index
        group.setdefault(skill_name.strip(), []).extend(
            alias for alias in _aliases(aliases) if skill_key(alias) not in existing
        )
        normalized = normalize_skill_dictionary(categories)
        if save and not save_skills_dictionary(normalized, self.filepath):
            return False
        self._install(normalized)
        return True
