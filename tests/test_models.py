"""Tests for baseline and Markov next-venue predictors.

Run from the repository root:
    pytest -q tests/test_models.py
"""
import pandas as pd

from src.models import get_model


def sample_training_data() -> pd.DataFrame:
    """Return deterministic training data with repeated venue transitions.

    Example:
        >>> len(sample_training_data())
        8
    """
    return pd.DataFrame(
        {
            "user_id": ["u1"] * 5 + ["u2"] * 3,
            "venue_id": ["A", "B", "A", "B", "C", "A", "B", "A"],
            "category": ["Cafe"] * 8,
            "lat": [40.7] * 8,
            "lon": [-74.0] * 8,
            "ts": pd.date_range("2024-01-01", periods=8, freq="D", tz="UTC"),
        }
    )


def test_baseline_returns_k_unique_venue_ids() -> None:
    """A fitted baseline returns k unique venue IDs when enough venues exist.

    Example:
        pytest -q tests/test_models.py::test_baseline_returns_k_unique_venue_ids
    """
    model = get_model("baseline")
    model.fit(sample_training_data())

    predictions = model.predict_topk(history=[], k=3)

    assert len(predictions) == 3
    assert len(set(predictions)) == 3
    assert all(isinstance(venue_id, str) for venue_id in predictions)


def test_markov_unseen_history_falls_back_to_baseline() -> None:
    """An unseen Markov state returns the baseline's ranked popular venues.

    Example:
        pytest -q tests/test_models.py::test_markov_unseen_history_falls_back_to_baseline
    """
    train_df = sample_training_data()
    markov = get_model("markov")
    baseline = get_model("baseline")
    markov.fit(train_df)
    baseline.fit(train_df)

    unseen_history = ["venue_never_seen"]
    markov_predictions = markov.predict_topk(unseen_history, k=3)
    baseline_predictions = baseline.predict_topk(unseen_history, k=3)

    assert markov_predictions == baseline_predictions
    assert len(markov_predictions) == 3
    assert len(set(markov_predictions)) == 3
