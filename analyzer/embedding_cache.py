"""Analysis-local embedding storage shared explicitly with role workers."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

_current = ContextVar("embedding_cache", default=None)


class EmbeddingCache:
    def __init__(self):
        self._lock = Lock()
        self._models = {}
        self._vectors = {}

    def resolve(self, model, texts, encode):
        # Keep the model alive so its identity cannot be recycled during analysis.
        key = id(model)
        with self._lock:
            self._models[key] = model
            vectors = self._vectors.setdefault(key, {})
            missing = list(dict.fromkeys(t for t in texts if t not in vectors))
            if missing:
                vectors.update(zip(missing, encode(model, missing)))
            return [vectors[t] for t in texts]

    def clear(self):
        with self._lock:
            self._vectors.clear()
            self._models.clear()


def current_cache():
    return _current.get()


@contextmanager
def embedding_scope(shared=None):
    existing = current_cache()
    cache = shared or existing or EmbeddingCache()
    token = _current.set(cache)
    try:
        yield cache
    finally:
        _current.reset(token)
        if shared is None and existing is None:
            cache.clear()
