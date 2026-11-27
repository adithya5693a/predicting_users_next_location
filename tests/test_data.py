"""Tests for the shared check-in loader and chronological split.

Run from the repository root:
    pytest -q tests/test_data.py
"""
import pandas as pd

from src.data.loader import get_user_history, time_split


def sample_checkins() -> pd.DataFrame:
    """Build a small deterministic fixture matching the six-column contract.

    Example:
        >>> len(sample_checkins())
        8
    """
    return pd.DataFrame(
        {
            "user_id": ["u1"] * 4 + ["u2"] * 4,
            "venue_id": ["a", "b", "c", "d", "p", "q", "r", "s"],
            "category": ["Cafe"] * 8,
            "lat": [40.7] * 8,
            "lon": [-74.0] * 8,
            "ts": pd.to_datetime(
                [
                    "2024-01-01T09:00:00Z", "2024-01-02T09:00:00Z",
                    "2024-01-03T09:00:00Z", "2024-01-04T09:00:00Z",
                    "2024-01-01T10:00:00Z", "2024-01-02T10:00:00Z",
                    "2024-01-03T10:00:00Z", "2024-01-04T10:00:00Z",
                ],
                utc=True,
            ),
        }
    )


def test_time_split_has_no_future_leakage() -> None:
    """Each user's training timestamps must precede their test timestamps.

    Example:
        pytest -q tests/test_data.py::test_time_split_has_no_future_leakage
    """
    train_df, test_df = time_split(sample_checkins(), train_frac=0.5)

    assert not train_df.empty
    assert not test_df.empty
    for user_id in set(train_df["user_id"]) & set(test_df["user_id"]):
        latest_train = train_df.loc[train_df["user_id"] == user_id, "ts"].max()
        earliest_test = test_df.loc[test_df["user_id"] == user_id, "ts"].min()
        assert latest_train < earliest_test


def test_get_user_history_returns_latest_n_in_chronological_order() -> None:
    """History is limited to n latest venue IDs and kept oldest-to-newest.

    Example:
        pytest -q tests/test_data.py::test_get_user_history_returns_latest_n_in_chronological_order
    """
    history = get_user_history(sample_checkins(), user_id="u1", n=2)

    assert history == ["c", "d"]
    assert len(history) <= 2
