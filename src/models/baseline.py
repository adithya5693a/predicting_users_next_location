"""Baseline model: most visited places (Member 3).

Ranks the venues in the user's own history by visit count, then fills the
remaining slots with the most popular venues overall.

Run the demo from the repo root:  python -m src.models.baseline
"""
from __future__ import annotations

from collections import Counter

import pandas as pd

from .base import Predictor


class BaselineModel(Predictor):
    """Most-visited-places predictor."""

    def __init__(self) -> None:
        super().__init__()
        self._global_counts: dict[str, int] = {}
        self._popular: list[str] = []

    def fit(self, train_df: pd.DataFrame) -> None:
        """Count venue popularity over train_df.

        Example:
            >>> m = BaselineModel(); m.fit(train_df)
        """
        super().fit(train_df)
        counts = train_df["venue_id"].astype(str).value_counts().to_dict()
        self._global_counts = counts
        self._popular = [v for v, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]

    def predict_topk(self, history: list[str], k: int = 5) -> list[str]:
        """Top-k venues: user's most visited first, then globally popular.

        Returns up to k unique venue_id strings, best first (fewer only if
        fewer distinct venues exist).

        Example:
            >>> m.predict_topk(["a", "a", "b"], k=3)
            ['a', 'b', 'c']
        """
        self._require_fitted()
        k = self._check_k(k)
        hist = [str(v) for v in (history or [])]
        ranked = sorted(
            Counter(hist).items(),
            key=lambda kv: (-kv[1], -self._global_counts.get(kv[0], 0), kv[0]),
        )
        result = [v for v, _ in ranked][:k]
        seen = set(result)
        for v in self._popular:
            if len(result) >= k:
                break
            if v not in seen:
                result.append(v)
                seen.add(v)
        return result


if __name__ == "__main__":
    ts = pd.date_range("2012-04-01", periods=8, freq="D", tz="UTC")
    df = pd.DataFrame(
        {
            "user_id": ["u1"] * 4 + ["u2"] * 4,
            "venue_id": ["a", "b", "a", "c", "c", "c", "d", "a"],
            "category": ["x"] * 8,
            "lat": [40.0] * 8,
            "lon": [-74.0] * 8,
            "ts": ts,
        }
    )
    m = BaselineModel()
    m.fit(df)
    out = m.predict_topk(["b", "b", "a"], k=3)
    assert out[0] == "b" and len(out) == 3 and len(set(out)) == 3
    assert len(m.predict_topk([], k=4)) == 4          # empty history -> popular
    assert len(m.predict_topk(["zzz"], k=2)) == 2     # unseen venue still fills k
    print("OK baseline:", out)
