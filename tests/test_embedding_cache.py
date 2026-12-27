import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from analyzer.embedding_cache import current_cache, embedding_scope
from analyzer.semantic_matcher import calculate_semantic_job_match, generate_embedding
from analyzer.nlp.transformer_model import SentenceTransformerModel


class Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        single = isinstance(texts, str)
        inputs = [texts] if single else texts
        self.calls.append(inputs)
        rows = np.array([[len(t), t.count("a"), 1] for t in inputs], dtype=np.float32)
        return rows[0] if single else rows


class EmbeddingTests(unittest.TestCase):
    def test_batch_and_scalar_parity(self):
        model = Encoder()
        inputs = ("resume", "Python", {"skills": " Python ", "summary": "resume"},
                  ["Java", "Java"], ["SQL"])
        result = calculate_semantic_job_match(*inputs, model=model)
        self.assertEqual(model.calls, [["resume", "Python", "Java", "SQL"]])

        class Scalar(Encoder):
            def encode(self, text, **kwargs):
                if isinstance(text, list):
                    raise TypeError
                return super().encode(text, **kwargs)

        expected = calculate_semantic_job_match(*inputs, model=Scalar())
        self.assertEqual(result, expected)
        self.assertIsNone(current_cache())

    def test_model_and_request_isolation(self):
        standard, multilingual = Encoder(), Encoder()
        with self.assertRaises(ValueError), embedding_scope() as cache:
            for model in (standard, multilingual, standard):
                generate_embedding("same", model)
            raise ValueError
        self.assertIsNone(current_cache())
        self.assertFalse(cache._vectors)
        with embedding_scope():
            generate_embedding("same", standard)
        self.assertEqual(len(standard.calls), 2)
        self.assertEqual(len(multilingual.calls), 1)

    def test_transformer_wrapper(self):
        model = SentenceTransformerModel()
        backend = Encoder()
        with patch.object(model, "_ensure_loaded", return_value=True), patch.object(model, "_model", backend):
            result = calculate_semantic_job_match("abc", "def", {"skills": "abc"}, model=model)
        self.assertEqual(backend.calls, [["abc", "def"]])
        self.assertEqual(result, calculate_semantic_job_match("abc", "def", {"skills": "abc"}, model=Encoder()))

    def test_concurrent_roles(self):
        model = Encoder()
        with embedding_scope() as cache:
            @embedding_scope(shared=cache)
            def evaluate(i):
                return calculate_semantic_job_match("resume", f"role {i}", {"summary": "bio"},
                                                    ["Python"], ["Docker"], model=model)

            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(evaluate, range(8)))
        self.assertTrue(all(r["status"] == "available" for r in results))
        counts = Counter(t for batch in model.calls for t in batch)
        self.assertEqual(len(counts), 12)
        self.assertEqual(set(counts.values()), {1})
