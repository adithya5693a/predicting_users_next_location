
import pandas as pd

from src.models import get_model


def training_data():
    return pd.DataFrame({
        "user_id": ["u1", "u1", "u1", "u2", "u2", "u2", "u2"],
        "venue_id": ["A", "B", "A", "B", "C", "D", "E"],
        "category": ["c"] * 7,
        "lat": [12.0] * 7,
        "lon": [77.0] * 7,
        "ts": pd.date_range("2024-01-01", periods=7, tz="UTC"),
    })


def test_baseline_returns_exactly_k_unique_predictions():
    model = get_model("baseline")
    model.fit(training_data())
    predictions = model.predict_topk(["A", "B"], k=5)

    assert isinstance(predictions, (list, tuple))
    assert len(predictions) == 5
    assert len(predictions) == len(set(predictions))


def test_markov_uses_baseline_fallback_for_unseen_history():
    df = training_data()
    baseline = get_model("baseline")
    markov = get_model("markov")
    baseline.fit(df)
    markov.fit(df)

    history = ["never_seen_venue"]

    assert list(markov.predict_topk(history, k=5)) == list(
        baseline.predict_topk(history, k=5)
    )
    
