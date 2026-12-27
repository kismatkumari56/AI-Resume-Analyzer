"""Request-scoped analysis outcomes. Never log analyzer inputs or exception messages."""

import logging

logger = logging.getLogger(__name__)


class AnalyzerRunner:
    CRITICAL = frozenset({"document", "score"})

    LABELS = {
        "ats_result": "ATS compatibility",
        "ats_audit": "ATS structural audit",
        "interview_prep": "Interview preparation",
        "roadmap_storage": "Saving roadmap progress",
        "anonymized": "Blind screening",
        "multilingual": "Language detection",
    }

    def __init__(self):
        self.status = {}
        self.warnings = []

    def unavailable(self, name, missing=()):
        state = "skipped" if missing else "failed"
        self.status[name] = state
        label = self.LABELS.get(name, name.replace("_", " ").capitalize())
        message = f"{label} is unavailable." if name in self.LABELS else f"Unavailable section: {label}."
        self.warnings.append({
            "analyzer": name,
            "status": state,
            "dependencies": list(missing),
            "message": message,
        })

    def run(self, name, function, *args, requires=(), **kwargs):
        missing = [key for key in requires if self.status.get(key) != "success"]
        if missing:
            self.unavailable(name, missing)
            return None
        try:
            result = function(*args, **kwargs)
        except Exception as error:
            logger.warning("Analyzer %s failed (%s)", name, type(error).__name__)
            self.unavailable(name)
            if name in self.CRITICAL:
                raise
            return None
        self.status[name] = "success"
        return result
