"""Base class for next-location predictors (Member 3).

Every model in src/models/ inherits from `Predictor` and follows the
shared contract:

    fit(train_df)                -> None
    predict_topk(history, k=5)   -> list[str]   (venue_ids, best first)

Run the demo from the repo root:  python -m src.models.base
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["user_id", "venue_id", "category", "lat", "lon", "ts"]

# config.yaml is owned by M1 and lives at the repo root. Read-only here.
_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"
_DEFAULTS = {"markov_order": 1, "history_len": 10, "seed": 42, "top_k": 5}


def _load_config(path: Path | None = None) -> dict:
    """Read config.yaml; fall back to contract defaults if it is missing.

    Example:
        >>> _load_config()["markov_order"]
        1
    """
    cfg = dict(_DEFAULTS)
    path = Path(path) if path else _CONFIG_PATH
    try:
        import yaml  # pyyaml is in the contract

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if isinstance(data, dict):
            cfg.update({k: v for k, v in data.items() if v is not None})
    except (OSError, ImportError, Exception):  # missing/invalid file -> defaults
        pass
    return cfg


class Predictor:
    """Common interface for all next-venue models."""

    def __init__(self) -> None:
        self._fitted = False
        self._user_tail: dict[str, list[str]] = {}

    def fit(self, train_df: pd.DataFrame) -> None:
        """Validate train_df and remember each user's last train venues.

        Subclasses call `super().fit(train_df)` first, then learn their own
        statistics. The remembered tails let `evaluate` give the first test
        check-in of a user a proper history.

        Example:
            >>> p = Predictor(); p.fit(df)  # df has the contract columns
        """
        missing = [c for c in REQUIRED_COLUMNS if c not in train_df.columns]
        if missing:
            raise ValueError(f"train_df is missing columns: {missing}")
        n = int(_load_config()["history_len"])
        ordered = train_df.sort_values(["user_id", "ts"], kind="mergesort")
        self._user_tail = {
            str(u): g["venue_id"].astype(str).tolist()[-n:]
            for u, g in ordered.groupby("user_id", sort=False)
        }
        self._fitted = True

    def predict_topk(self, history: list[str], k: int = 5) -> list[str]:
        """Return up to k venue_ids, best first. Implemented by subclasses."""
        raise NotImplementedError

    # ---- helpers for subclasses -------------------------------------
    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Model is not fitted. Call fit(train_df) first.")

    @staticmethod
    def _check_k(k: int) -> int:
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}")
        return k


if __name__ == "__main__":
    demo = pd.DataFrame(
        {
            "user_id": ["u1", "u1"],
            "venue_id": ["a", "b"],
            "category": ["Cafe", "Bar"],
            "lat": [40.7, 40.8],
            "lon": [-74.0, -73.9],
            "ts": pd.to_datetime(["2012-04-03", "2012-04-04"], utc=True),
        }
    )
    p = Predictor()
    try:
        p.predict_topk([], 1)
    except NotImplementedError:
        print("OK: base predict_topk is abstract")
    try:
        p._require_fitted()
    except RuntimeError as e:
        print("OK: unfitted ->", e)
    p.fit(demo)
    assert p._user_tail == {"u1": ["a", "b"]}
    print("OK: fit stored user tails")
