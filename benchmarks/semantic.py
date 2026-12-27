"""Run python -m benchmarks.semantic with a deterministic offline encoder.

Compare the scalar path with shared inference for eight role descriptions.
Peak memory covers tracemalloc allocations, excluding native model memory.
"""

from contextlib import ExitStack
from time import perf_counter
import tracemalloc
from unittest.mock import patch

import numpy as np

from analyzer import semantic_matcher as matcher
from analyzer.embedding_cache import embedding_scope


class Encoder:
    def __init__(self):
        self.calls = self.inputs = 0

    def encode(self, texts, **kwargs):
        single = isinstance(texts, str)
        values = [texts] if single else texts
        self.calls += 1
        self.inputs += len(values)
        rows = np.stack([np.sin(np.arange(384, dtype=np.float32) + len(t)) for t in values])
        return rows[0] if single else rows


def run(shared):
    model = Encoder()
    sections = {"summary": "Backend engineer", "experience": "Built services"}
    with ExitStack() as stack:
        if shared:
            stack.enter_context(embedding_scope())
        else:
            stack.enter_context(patch.object(matcher, "generate_embedding",
                                             lambda text, model: matcher._encode_one(model, text)))
            stack.enter_context(patch.object(matcher, "_prefetch", lambda *args: None))
        tracemalloc.start()
        start = perf_counter()
        results = [
            matcher.calculate_semantic_job_match(
                "Backend engineer with experience building services", f"Role {i} requires Docker",
                sections, ["Python", "SQL"], ["Docker", "AWS"], model=model,
            )
            for i in range(8)
        ]
        elapsed = perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    assert all(result["status"] == "available" for result in results)
    print("shared" if shared else "scalar", model.calls, "calls,", model.inputs,
          "inputs,", round(elapsed * 1000, 2), "ms,", peak, "peak bytes")
    return results


if __name__ == "__main__":
    before = run(False)
    after = run(True)
    assert before == after
