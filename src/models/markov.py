"""Markov-chain model (Member 3).

Learns venue -> next venue transitions from train_df. The state is the last
`markov_order` venues (from config.yaml, default 1). If the state was never
seen, it falls back to the baseline.

Run the demo from the repo root:  python -m src.models.markov
"""
from __future__ import annotations

from collections import Counter, defaultdict

import pandas as pd

from .base import Predictor, _load_config
from .baseline import BaselineModel


class MarkovModel(Predictor):
    """Order-n Markov next-venue predictor."""

    def __init__(self) -> None:
        super().__init__()
        order = _load_config()["markov_order"]
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            raise ValueError(f"markov_order must be an integer >= 1, got {order!r}")
        self.order: int = order
        self._transitions: dict[tuple, Counter] = {}
        self._baseline = BaselineModel()

    def fit(self, train_df: pd.DataFrame) -> None:
        """Learn transition counts per user sequence (time-ordered).

        Example:
            >>> m = MarkovModel(); m.fit(train_df)
        """
        super().fit(train_df)
        self._baseline.fit(train_df)
        trans: dict[tuple, Counter] = defaultdict(Counter)
        ordered = train_df.sort_values(["user_id", "ts"], kind="mergesort")
        for _, g in ordered.groupby("user_id", sort=False):
            seq = g["venue_id"].astype(str).tolist()
            for i in range(self.order, len(seq)):
                trans[tuple(seq[i - self.order : i])][seq[i]] += 1
        self._transitions = dict(trans)

    def predict_topk(self, history: list[str], k: int = 5) -> list[str]:
        """Top-k next venues by transition count; baseline if state unseen.

        If the state is known but has fewer than k next venues, the rest is
        topped up from the baseline (no duplicates).

        Example:
            >>> m.predict_topk(["a"], k=2)
            ['b', 'c']
        """
        self._require_fitted()
        k = self._check_k(k)
        hist = [str(v) for v in (history or [])]
        if len(hist) < self.order:
            return self._baseline.predict_topk(hist, k)
        counts = self._transitions.get(tuple(hist[-self.order :]))
        if not counts:
            return self._baseline.predict_topk(hist, k)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        result = [v for v, _ in ranked][:k]
        if len(result) < k:
            seen = set(result)
            for v in self._baseline.predict_topk(hist, k + len(seen)):
                if len(result) >= k:
                    break
                if v not in seen:
                    result.append(v)
                    seen.add(v)
        return result


if __name__ == "__main__":
    ts = pd.date_range("2012-04-01", periods=9, freq="D", tz="UTC")
    df = pd.DataFrame(
        {
            "user_id": ["u1"] * 5 + ["u2"] * 4,
            "venue_id": ["a", "b", "a", "b", "c", "a", "b", "a", "c"],
            "category": ["x"] * 9,
            "lat": [40.0] * 9,
            "lon": [-74.0] * 9,
            "ts": ts,
        }
    )
    m = MarkovModel()
    m.fit(df)
    out = m.predict_topk(["a"], k=2)
    assert out[0] == "b", out                     # a -> b is most frequent
    assert len(out) == 2
    unseen = m.predict_topk(["never_seen"], k=3)  # fallback to baseline
    assert len(unseen) == 3
    assert len(m.predict_topk([], k=3)) == 3      # empty history -> baseline
    print("OK markov:", out, "| fallback:", unseen)
