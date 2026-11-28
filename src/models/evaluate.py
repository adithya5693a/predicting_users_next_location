"""Evaluation of next-venue models (Member 3).

Walks through each user's test check-ins in time order and predicts every
one from the history before it. Top-k accuracy = share of check-ins whose
true venue is inside the model's top-k list.

Run the demo from the repo root:  python -m src.models.evaluate
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd

from .base import REQUIRED_COLUMNS, _load_config

# Repo-root models/metrics.json (NOT src/models/).
METRICS_PATH = Path(__file__).resolve().parents[2] / "models" / "metrics.json"


def _model_key(model) -> str | None:
    for attr in ("name", "model_name"):
        val = getattr(model, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    cls_name = type(model).__name__.lower()
    if cls_name.startswith("baseline"):
        return "baseline"
    if cls_name.startswith("markov"):
        return "markov"
    return None


def evaluate(model, test_df: pd.DataFrame, ks=(1, 5)) -> dict:
    """Compute top-k accuracy and return {"top1": x, "top5": y}.

    The model must already be fitted. Each user's history starts with their
    last train venues (kept inside the model) and grows with each test
    check-in.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in test_df.columns]
    if missing:
        raise ValueError(f"test_df is missing columns: {missing}")
    ks = tuple(int(k) for k in ks)
    if not ks or any(k < 1 for k in ks):
        raise ValueError(f"ks must be positive integers, got {ks!r}")

    history_len = int(_load_config()["history_len"])
    tails = getattr(model, "_user_tail", {})
    max_k = max(ks)
    hits = {k: 0 for k in ks}
    total = 0

    ordered = test_df.sort_values(["user_id", "ts"], kind="mergesort")
    for user, g in ordered.groupby("user_id", sort=False):
        history = list(tails.get(str(user), []))
        for true_venue in g["venue_id"].astype(str):
            preds = model.predict_topk(history[-history_len:], k=max_k)
            for k in ks:
                if true_venue in preds[:k]:
                    hits[k] += 1
            total += 1
            history.append(true_venue)

    result = {f"top{k}": (hits[k] / total if total else 0.0) for k in ks}

    key = _model_key(model)
    if key is not None:
        try:
            existing: dict = {}
            if METRICS_PATH.exists():
                loaded = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = {
                        k: v for k, v in loaded.items() if isinstance(v, dict)
                    }
            existing[key] = result
            METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
            METRICS_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        except (OSError, json.JSONDecodeError) as e:
            warnings.warn(f"Could not save metrics to {METRICS_PATH}: {e}")

    return result


if __name__ == "__main__":
    import sys
    import tempfile

    sys.modules[__name__].METRICS_PATH = Path(tempfile.mkdtemp()) / "models" / "metrics.json"
    from . import get_model

    seq = ["a", "b", "c"] * 10
    df = pd.DataFrame(
        {
            "user_id": ["u1"] * 30,
            "venue_id": seq,
            "category": ["x"] * 30,
            "lat": [40.0] * 30,
            "lon": [-74.0] * 30,
            "ts": pd.date_range("2012-04-01", periods=30, freq="D", tz="UTC"),
        }
    )
    train, test = df.iloc[:24], df.iloc[24:]   # manual split for the demo only
    for name in ("baseline", "markov"):
        model = get_model(name)
        model.fit(train)
        res = evaluate(model, test)
        assert set(res) == {"top1", "top5"} and 0.0 <= res["top1"] <= res["top5"] <= 1.0
        print(f"OK {name}:", res)
    assert get_model("markov") is not None
    print("metrics saved to", sys.modules[__name__].METRICS_PATH.exists() and "temp dir (demo)")
