import pandas as pd
import pytest

from src.data.loader import time_split, get_user_history


def sample_checkins():
    return pd.DataFrame({
        "user_id": ["u1", "u1", "u1", "u2", "u2"],
        "venue_id": ["v1", "v2", "v3", "v4", "v5"],
        "category": ["c"] * 5,
        "lat": [12.0] * 5,
        "lon": [77.0] * 5,
        "ts": pd.to_datetime([
            "2024-01-01T00:00:00Z",
            "2024-01-02T00:00:00Z",
            "2024-01-03T00:00:00Z",
            "2024-01-01T00:00:00Z",
            "2024-01-02T00:00:00Z",
        ], utc=True),
    })


def test_time_split_keeps_future_rows_out_of_training():
    df = sample_checkins()
    train, test = time_split(df, train_frac=0.67)

    for user_id in df["user_id"].unique():
        user_train = train[train.user_id == user_id]
        user_test = test[test.user_id == user_id]
        if not user_test.empty:
            assert user_train.ts.max() < user_test.ts.min()


def test_get_user_history_returns_latest_n_in_chronological_order():
    df = sample_checkins()
    history = get_user_history(df, "u1", n=2)
    assert history == ["v2", "v3"]


def test_get_user_history_zero_returns_empty_list():
    df = sample_checkins()
    assert get_user_history(df, "u1", n=0) == []


def test_get_user_history_negative_n_raises_value_error():
    df = sample_checkins()
    with pytest.raises(ValueError):
        get_user_history(df, "u1", n=-1)
        
