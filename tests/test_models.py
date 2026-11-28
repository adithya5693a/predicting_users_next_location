import pandas as pd

from src.models import get_model


def training_data():
    return pd.DataFrame({
        "user_id": ["u1", "u1", "u1", "u2", "u2"],
        "venue_id": ["A", "B", "A", "B", "C"],
        "category": ["c"] * 5,
        "lat": [12.0] * 5,
        "lon": [77.0] * 5,
        "ts": pd.date_range("2024-01-01", periods=5, tz="UTC"),
    })


def test_baseline_returns_unique_predictions_up_to_k():
    model = get_model("baseline")
    model.fit(training_data())
    predictions = model.predict("u1", ["A", "B"], k=5)

    assert isinstance(predictions, (list, tuple))
    assert len(predictions) <= 5
    assert len(predictions) == len(set(predictions))


def test_markov_uses_baseline_fallback_for_unseen_history():
    df = training_data()
    baseline = get_model("baseline")
    markov = get_model("markov")
    baseline.fit(df)
    markov.fit(df)

    history = ["never_seen_venue"]
    assert list(markov.predict("u1", history, k=5)) == list(
        baseline.predict("u1", history, k=5)
    )
    
