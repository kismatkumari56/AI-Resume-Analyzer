"""Recognize explicit choices between known job skills before flattening them."""

import re
from functools import lru_cache
from typing import NamedTuple

from analyzer.skill_dictionary import (
    AMBIGUOUS_TERMS, _AFTER_AMBIGUOUS, _compile_term, _term_to_regex,
)
from analyzer.skill_taxonomy import SKILL_GRAPH, normalize_skill

_NUMBER_WORDS = "zero one two three four five six seven eight nine ten".split()
_MINIMUM = re.compile(
    r"(?<!\w)(?:(?:at\s+least|minimum(?:\s+of)?|any)\s+)?"
    r"(?P<count>[+-]?\d+(?:[./-]\d+)?|any|" + "|".join(_NUMBER_WORDS) + r")\s+of"
    r"(?:\s+the\s+following(?:\s+skills)?)?\s*:?\s*\(?\s*$", re.I,
)


class _SkillSpan(NamedTuple):
    start: int
    end: int
    name: str


@lru_cache(maxsize=1)
def _vocabulary():
    """Extend the job vocabulary with aliases for those same skills."""
    from analyzer.job_matcher import JOB_SKILLS, SKILL_ALIASES

    # Short abbreviations must be explicitly enabled by the job matcher.
    aliases = {
        alias: skill for skill in JOB_SKILLS
        for alias in SKILL_GRAPH.get(skill, {}).get("aliases", []) if len(alias) > 2
    }
    aliases.update(SKILL_ALIASES)
    terms = {name.lower() for name in JOB_SKILLS} | aliases.keys()

    # Longest first keeps multiword and dotted aliases in a single span.
    names = "|".join(_term_to_regex(s) for s in sorted(terms, key=len, reverse=True))
    pattern = re.compile(r"(?<![\w.#+])(?:" + names + r")(?![\w#+]|\.\w)")
    ambiguous = {term: _compile_term(term) for term in AMBIGUOUS_TERMS & terms}
    return pattern, ambiguous, aliases


@lru_cache(maxsize=1)
def choice_alias_patterns():
    """Return parser aliases and conservative patterns for ambiguous claims."""
    _, ambiguous, aliases = _vocabulary()
    patterns = [(name, [_compile_term(alias)]) for alias, name in aliases.items()]
    # The dictionary expects a delimiter before ambiguous terms. A claim
    # may instead end with one of them. Keep the trailing skill boundary.
    trailing = {}
    for term in ambiguous:
        pattern = re.compile(
            rf"(?<![\w.#+]){re.escape(term)}" + _AFTER_AMBIGUOUS, re.I | re.M
        )
        trailing[normalize_skill(aliases.get(term, term))] = pattern
    return patterns, trailing


def _skill_spans(text):
    """Keep the connector text outside the spans, even for contextual terms."""
    pattern, ambiguous, aliases = _vocabulary()
    hits = list(pattern.finditer(text))
    # An explicit OR between known skills supplies context even when the
    # surrounding prose would exclude a short language name on its own.
    alternatives = set()
    for left, right in zip(hits, hits[1:]):
        if re.fullmatch(r"\s*,?\s*or\s*", text[left.end():right.start()]):
            alternatives.update((left.start(), right.start()))
    valid_ends = {}
    for hit in hits:
        term = hit.group()
        if term in ambiguous and hit.start() not in alternatives:
            if term not in valid_ends:
                valid_ends[term] = {m.end() for m in ambiguous[term].finditer(text)}
            if hit.end() not in valid_ends[term]:
                continue
        yield _SkillSpan(hit.start(), hit.end(), normalize_skill(aliases.get(term, term)))


def _minimum(prefix):
    match = _MINIMUM.search(prefix)
    if not match:
        return None
    value = match["count"]
    if value == "any":
        return 1
    if value in _NUMBER_WORDS:
        return _NUMBER_WORDS.index(value)
    # A signed, fractional or unbounded count cannot authorize a choice.
    return int(value) if value.isdecimal() and len(value) <= 3 else 0


def _individual(names, level):
    for name in dict.fromkeys(names):
        yield {"level": level, "options": [name], "minimum": 1}


def _list_minimum(prefix, suffix, connectors):
    """Only relax a complete list whose connectors have a clear meaning."""
    minimum = _minimum(prefix)
    if minimum and re.fullmatch(r",?\s*and\s*\(", suffix):
        # A separate parenthesized requirement follows this counted list.
        suffix = ""
    # A dangling separator may hide an unknown option on either side.
    if (re.search(r"(?:[,/&]|\b(?:and|or))$", prefix)
            or re.match(r"(?:[,/&]|(?:and|or)\b)", suffix)):
        return None
    if "and" in connectors and len(connectors) > 1:
        return None
    if minimum is None and "or" in connectors:
        return 1
    return minimum


def parse_fragment(text, level):
    """Yield ordered requirements. Only explicit lists can relax a requirement."""
    text = text.lower()
    hits = list(_skill_spans(text))
    # Support one level of balanced parentheses. With incomplete or nested
    # expressions retain the individual skills instead of guessing precedence.
    if (not re.fullmatch(r"[^()]*(?:\([^()]*\)[^()]*)*", text)
            or re.search(r"\bor\s*\(|\)\s*,?\s*or\b", text)):
        yield from _individual((hit.name for hit in hits), level)
        return

    start = 0
    while start < len(hits):
        previous_end = hits[start - 1].end if start else 0
        prefix = text[previous_end:hits[start].start].strip()
        connectors = []
        end = start + 1
        while end < len(hits):
            separator = text[hits[end - 1].end:hits[end].start].strip()
            if separator == ",":
                # A comma following an OR chain starts a separate requirement.
                if connectors and connectors[-1] == "or":
                    break
            else:
                joiner = re.fullmatch(r",?\s*(and|or)", separator)
                if not joiner:
                    break
                connectors.append(joiner[1])
            end += 1

        next_start = hits[end].start if end < len(hits) else len(text)
        suffix = text[hits[end - 1].end:next_start].strip()
        # Plain commas between known runs are boundaries, not missing options.
        if start and prefix == ",":
            prefix = ""
        if end < len(hits) and suffix == ",":
            suffix = ""
        minimum = _list_minimum(prefix, suffix, connectors)
        options = list(dict.fromkeys(hit.name for hit in hits[start:end]))
        if minimum and minimum <= len(options):
            yield {"level": level, "options": options, "minimum": minimum}
        else:
            yield from _individual(options, level)
        start = end


def _merge_duplicates(groups):
    """Prefer required, then the stronger count, preserving first-seen order."""
    unique = {}
    for group in groups:
        key = frozenset(group["options"])
        previous = unique.get(key)
        if previous is None:
            unique[key] = group
        elif (group["level"] == "required", group["minimum"]) > (
            previous["level"] == "required", previous["minimum"]
        ):
            unique[key] = {**group, "options": previous["options"]}
    return unique.values()


def unique_groups(groups):
    """Resolve conflicting minima before expanding all-required lists."""
    expanded = []
    for group in _merge_duplicates(groups):
        if group["minimum"] == len(group["options"]) > 1:
            expanded.extend(_individual(group["options"], group["level"]))
        else:
            expanded.append(group)
    # An expanded item can also have been listed separately.
    return list(_merge_duplicates(expanded))


def choice_label(options, minimum):
    if minimum == 1:
        return " or ".join(options)
    return f"{minimum} of " + ", ".join(options)


def outstanding_requirements(groups):
    """Yield one learning task per unmet requirement using evaluated evidence."""
    for group in groups:
        remaining = group["remaining"]
        if not remaining:
            continue
        if len(group["options"]) == 1:
            # Related single skills are already covered in the legacy gap list.
            if not group.get("related"):
                yield {"skill": group["options"][0]}
            continue

        matched = set(group["matched"])
        options = [name for name in group["options"] if name not in matched]
        label = choice_label(options, remaining)
        yield {
            "skill": label,
            "options": options,
            "remaining": remaining,
            "level": group["level"],
            "action": f"Choose one of {label}" if remaining == 1 else f"Choose {label}",
        }


def evaluate_groups(groups, matching, related):
    """Count evidence once per group, preferring exact to semantic matches.

    A related skill may improve the weighted score, but cannot by itself
    demonstrate an explicit choice. Keep unresolved choices actionable.
    """
    exact = set(matching)
    by_option = {}
    for item in related:
        by_option.setdefault(item["required_skill"], []).append(item)

    for group in groups:
        options = group["options"]
        minimum = group["minimum"]
        matched = [name for name in options if name in exact]
        unmatched = [name for name in options if name not in exact]
        needed = max(0, minimum - len(matched))
        order = {name: index for index, name in enumerate(unmatched)}
        candidates = [item for name in unmatched for item in by_option.get(name, ())]
        # Prefer the highest similarity, then JD order and canonical skill name.
        candidates.sort(key=lambda item: (
            -item["similarity"], order[item["required_skill"]], item["matched_skill"].casefold()
        ))
        used = set(matched)
        credited = set()
        partial = []
        for item in candidates:
            if len(partial) == needed:
                break
            target = item["required_skill"]
            evidence = item["matched_skill"]
            if target in credited or evidence in used:
                continue
            partial.append(item)
            credited.add(target)
            used.add(evidence)

        yield {
            **group,
            "label": choice_label(options, minimum),
            "matched": matched,
            "remaining": needed,
            "gap": choice_label(unmatched, needed) if needed else None,
            "related": partial,
        }
