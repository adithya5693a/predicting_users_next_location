"""Run model evaluation for baseline and markov and write nested metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

from src.data.loader import load_checkins, time_split

from . import get_model
from .base import _load_config
from .evaluate import METRICS_PATH, evaluate

MODELS_TO_RUN = ("baseline", "markov")
NYC_CLEANED_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "nyc_cleaned.csv"


def main() -> dict:
    cfg = _load_config()
    data_path = NYC_CLEANED_PATH if NYC_CLEANED_PATH.exists() else cfg.get("data_path")

    df = load_checkins(data_path)
    train_df, test_df = time_split(df)

    nested: dict[str, dict[str, float]] = {}
    for name in MODELS_TO_RUN:
        model = get_model(name)
        model.fit(train_df)
        nested[name] = evaluate(model, test_df)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(nested, indent=2), encoding="utf-8")
    print(json.dumps(nested, indent=2))
    return nested


if __name__ == "__main__":
    main()
