"""Abstract base interface for pluggable NLP models (Issue #37).

Defines the contract that all NLP model implementations must satisfy.
"""

from abc import ABC, abstractmethod
import hashlib
import re
from typing import List, Optional
import numpy as np

# Keep technical suffixes/prefixes (c++, c#, .net, node.js) while dropping
# surrounding sentence punctuation.
_TOKEN_PATTERN = re.compile(r"\.?[a-zA-Z0-9_][a-zA-Z0-9_+#]*(?:[.-][a-zA-Z0-9_+#]+)*\+?")


def stable_hash(value: str) -> int:
    """Return a deterministic 64-bit integer hash independent of PYTHONHASHSEED."""
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def tokenize_technical_text(text: str) -> List[str]:
    """Extract lowercase technical tokens without stripping +, #, or leading dots."""
    tokens: List[str] = []
    for match in _TOKEN_PATTERN.finditer(text):
        token = match.group(0).lower().rstrip(".-")
        # An ellipsis immediately before a word is punctuation, not a dot-prefixed term.
        if token.startswith(".") and match.start() > 0 and text[match.start() - 1] == ".":
            token = token.lstrip(".")
        if token:
            tokens.append(token)
    return tokens


class BaseNLPModel(ABC):
    """Abstract base class for all pluggable NLP analysis models."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the unique string identifier for this NLP model implementation."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Check whether the model and all required dependencies are available."""
        pass

    @abstractmethod
    def generate_embedding(self, text: Optional[str]) -> Optional[np.ndarray]:
        """Generate a dense numerical vector representation (embedding) for text.

        Args:
            text: Input string.

        Returns:
            1D numpy array representing the embedding vector, or None if unavailable.
        """
        pass

    @abstractmethod
    def compute_similarity(self, text1: Optional[str], text2: Optional[str]) -> float:
        """Compute semantic or lexical similarity between two text snippets.

        Args:
            text1: First text snippet.
            text2: Second text snippet.

        Returns:
            Similarity score bounded in range [0.0, 1.0].
        """
        pass
