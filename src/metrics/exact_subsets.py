"""Exact feature-selection benchmarks for low-dimensional fid+ and fid- curves."""
from __future__ import annotations

import numpy as np

from src.metrics.faithfulness import _f


class SubsetGrid:
    """Index subsets by bit mask. Bit i selects feature i for removal or retention."""

    def __init__(self, d: int):
        # Keep the single forward batch bounded. The main experiments use d=10.
        if not 2 <= d <= 12:
            raise ValueError("Exact enumeration supports 2 to 12 features")
        self.d = d
        self.bits = 1 << np.arange(d)
        ids = np.arange(1 << d)
        self.masks = (ids[:, None] & self.bits) != 0
        sizes = self.masks.sum(axis=1)
        self.levels = [ids[sizes == k] for k in range(1, d)]
        self.parents = []
        for k, level in enumerate(self.levels, start=1):
            # Removing each present bit gives all k immediate predecessors.
            rows, features = np.nonzero(self.masks[level])
            self.parents.append((level[rows] ^ self.bits[features]).reshape(-1, k))

    def logits(self, model, x: np.ndarray) -> np.ndarray:
        """Target logit of every retained subset, indexed by its bit mask."""
        if x.shape != (self.d,):
            raise ValueError("Point dimension does not match the subset grid")
        return _f(model, np.where(self.masks, x, 0.0))

    def evaluate(self, model, x: np.ndarray) -> tuple[np.ndarray, float]:
        """Return [fid+, -fid-] per subset (larger is better), plus prediction sign."""
        return self.scores_from_logits(self.logits(model, x))

    def scores_from_logits(self, logits: np.ndarray) -> tuple[np.ndarray, float]:
        """Reuse the same forward batch for attribution and both signed metrics."""
        if logits.shape != (len(self.masks),):
            raise ValueError("Expected one logit per subset")
        sign = 1.0 if logits[-1] >= 0 else -1.0
        drop = sign * (logits[-1] - logits)
        # Complement of mask i is 2**d - 1 - i. A reversed lookup scores removal.
        return np.column_stack((drop[::-1], -drop)), sign

    def bounds(self, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Best independent scores at each k, and best single-order mean per metric.

        Every feature ranking traces a nested chain of subsets. For each subset,
        extend the best chain ending at any of its immediate predecessors. Exclude
        empty/full endpoints, as in fid_summary. Optimize each column independently.
        """
        best_sum = np.zeros_like(scores)
        best_by_size = []
        for level, parents in zip(self.levels, self.parents):
            best_by_size.append(scores[level].max(axis=0))
            best_sum[level] = scores[level] + best_sum[parents].max(axis=1)
        best_order = best_sum[self.levels[-1]].max(axis=0) / (self.d - 1)
        return np.stack(best_by_size), best_order

    def curve(self, scores: np.ndarray, priority: np.ndarray) -> np.ndarray:
        """Take the highest priorities first, breaking ties in feature order."""
        order = np.argsort(-priority, kind="stable")
        prefixes = np.cumsum(self.bits[order])
        return scores[prefixes[:-1]]
