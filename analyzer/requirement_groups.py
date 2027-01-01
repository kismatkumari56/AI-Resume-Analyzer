"""Recognize explicit choices between known job skills before flattening them."""

import re
from functools import lru_cache

_NUMBER_WORDS = "one two three four five six seven eight nine ten".split()
_MINIMUM = re.compile(
    r"\b(?:(?:at\s+least|minimum(?:\s+of)?|any)\s+)?"
    r"(?P<count>\d+|any|" + "|".join(_NUMBER_WORDS) + r")\s+of"
    r"(?:\s+the\s+following(?:\s+skills)?)?\s*:?\s*\(?\s*$", re.I,
)


@lru_cache(maxsize=1)
def _vocabulary():
    # Use the same terms and boundaries as the JD parser. Longest first keeps
    # multiword aliases such as "Google Cloud Platform" in a single span.
    from analyzer.job_matcher import JOB_SKILLS, SKILL_ALIASES

    terms = {name.lower(): name for name in JOB_SKILLS}
    terms.update(SKILL_ALIASES)
    names = "|".join(re.escape(s) for s in sorted(terms, key=len, reverse=True))
    return terms, re.compile(r"(?<![\w#+])(?:" + names + r")(?![\w#+])")


def _minimum(prefix):
    match = _MINIMUM.search(prefix)
    if not match:
        return None
    value = match["count"]
    if value == "any":
        return 1
    if value.isdigit():
        # Never parse an unbounded integer from a job description.
        return int(value) if len(value) <= 3 else 0
    return _NUMBER_WORDS.index(value) + 1


def parse_fragment(text, level):
    """Yield ordered requirements. Only explicit lists can relax a requirement."""
    terms, pattern = _vocabulary()
    text = text.lower()
    hits = list(pattern.finditer(text))
    # Support one level of balanced parentheses. With incomplete or nested
    # expressions retain the individual skills instead of guessing precedence.
    if not re.fullmatch(r"[^()]*(?:\([^()]*\)[^()]*)*", text):
        for name in dict.fromkeys(terms[hit.group()] for hit in hits):
            yield {"level": level, "options": [name], "minimum": 1}
        return
    start = 0
    while start < len(hits):
        previous_end = hits[start - 1].end() if start else 0
        prefix = text[previous_end:hits[start].start()]
        minimum = _minimum(prefix)
        end = start + 1
        has_or = False
        while end < len(hits):
            separator = text[hits[end - 1].end():hits[end].start()].strip()
            joiner = separator.lstrip(",").strip()
            if joiner == "or":
                has_or = True
            elif separator == "," and not has_or:
                pass
            elif joiner != "and" or minimum is None:
                break
            end += 1

        options = list(dict.fromkeys(terms[hit.group()] for hit in hits[start:end]))
        # An unknown alternative must not silently turn a partial list into
        # a complete choice. Keep the ordinary skill inventory in that case.
        next_start = hits[end].start() if end < len(hits) else len(text)
        suffix = text[hits[end - 1].end():next_start]
        incomplete = (
            re.search(r"\bor\s*$", prefix)
            or re.match(r"\s*,?\s*or\b", suffix)
            or (minimum is not None and suffix.lstrip().startswith(","))
        )
        if minimum is None and has_or:
            minimum = 1
        if not incomplete and minimum and minimum < len(options):
            yield {"level": level, "options": options, "minimum": minimum}
        else:
            for name in options:
                yield {"level": level, "options": [name], "minimum": 1}
        start = end


def unique_groups(groups):
    """Deduplicate lists regardless of order, retaining the stronger requirement."""
    unique = {}
    for group in groups:
        key = frozenset(group["options"])
        previous = unique.get(key)
        if previous is None or (group["level"] == "required", group["minimum"]) > (
            previous["level"] == "required", previous["minimum"]
        ):
            unique[key] = group
    return list(unique.values())


def choice_label(options, minimum):
    if minimum == 1:
        return " or ".join(options)
    return f"{minimum} of " + ", ".join(options)


def evaluate_groups(groups, matching, related):
    """Count evidence once per group, preferring exact to semantic matches.

    A related skill may improve the weighted score, but cannot by itself
    demonstrate an explicit choice. Keep unresolved choices actionable.
    """
    from analyzer.skill_taxonomy import normalize_skill

    exact = set(matching)
    by_option = {item["required_skill"]: item for item in related}
    for group in groups:
        options = group["options"]
        minimum = group["minimum"]
        matched = [name for name in options if name in exact]
        unmatched = [name for name in options if name not in exact]
        needed = max(0, minimum - len(matched))
        candidates = [by_option[name] for name in unmatched if name in by_option]
        used = {normalize_skill(name) for name in matched}
        partial = []
        for item in sorted(candidates, key=lambda m: m["similarity"], reverse=True):
            if len(partial) == needed:
                break
            evidence = normalize_skill(item["matched_skill"])
            if evidence not in used:
                partial.append(item)
                used.add(evidence)

        yield {
            **group,
            "label": choice_label(options, minimum),
            "matched": matched,
            "remaining": needed,
            "gap": choice_label(unmatched, needed) if needed else None,
            "related": partial,
        }
