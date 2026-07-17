"""Query-time top-k margin certificates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .codec import FrozenBasisBank


@dataclass(frozen=True)
class QueryCertificate:
    ids: np.ndarray
    scores: np.ndarray
    decoded_boundary_margin: float
    effective_score_error: float
    compression_certified: bool


def exact_scan_with_certificate(
    bank: FrozenBasisBank,
    query: np.ndarray,
    k: int,
) -> QueryCertificate:
    """Exact factor scan with an online decoded-margin certificate.

    If the decoded top-k boundary exceeds twice ``||q|| * epsilon``, the same
    set is the exact top-k set of the uncompressed memories.
    """

    vector = np.asarray(query, dtype=np.float32)
    if vector.shape != (bank.dimension,):
        raise ValueError("query dimension does not match bank")
    ids, scores = bank.exact_scan(vector, min(k + 1, bank.count))
    top_ids = ids[:k]
    top_scores = scores[:k]
    margin = float("inf") if ids.size <= k or k == 0 else float(scores[k - 1] - scores[k])
    effective_error = float(np.linalg.norm(vector) * bank.epsilon)
    return QueryCertificate(
        ids=top_ids,
        scores=top_scores,
        decoded_boundary_margin=margin,
        effective_score_error=effective_error,
        compression_certified=bool(margin > 2.0 * effective_error),
    )
