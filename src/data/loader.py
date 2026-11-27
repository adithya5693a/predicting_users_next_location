"""Load, split, and retrieve histories from check-in datasets."""

from pathlib import Path
from typing import Union

import pandas as pd

CONTRACT_COLUMNS = ["user_id", "venue_id", "category", "lat", "lon", "ts"]


def load_checkins(path: Union[str, Path]) -> pd.DataFrame:
    """Read check-ins, validate contract fields, normalize UTC timestamps, and sort them."""

    df = pd.read_csv(path)

    missing_columns = [col for col in CONTRACT_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df[CONTRACT_COLUMNS].copy()

    for col in ["user_id", "venue_id", "category"]:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace("", pd.NA)

    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True)

    df = df.dropna(subset=CONTRACT_COLUMNS)

    df = df[
        df["lat"].between(-90, 90) &
        df["lon"].between(-180, 180)
    ]

    df = df.sort_values(["user_id", "ts"]).reset_index(drop=True)

    return df[CONTRACT_COLUMNS]


def time_split(
    df: pd.DataFrame,
    train_frac: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's chronological check-ins into train and test sets."""

    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be strictly between 0 and 1")

    if not set(CONTRACT_COLUMNS).issubset(df.columns):
        raise ValueError(f"DataFrame must contain: {CONTRACT_COLUMNS}")

    ordered = df.sort_values(["user_id", "ts"]).copy()

    train_parts, test_parts = [], []

    for _, group in ordered.groupby("user_id", sort=False):
        group = group.sort_values("ts")

        if len(group) < 2:
            train_parts.append(group)
            continue

        split_idx = int(len(group) * train_frac)
        split_idx = max(1, min(split_idx, len(group) - 1))

        train_parts.append(group.iloc[:split_idx])
        test_parts.append(group.iloc[split_idx:])

    train_df = (
        pd.concat(train_parts).sort_values(["user_id", "ts"])
        if train_parts
        else ordered.iloc[0:0]
    )

    test_df = (
        pd.concat(test_parts).sort_values(["user_id", "ts"])
        if test_parts
        else ordered.iloc[0:0]
    )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def get_user_history(
    df: pd.DataFrame,
    user_id: str,
    n: int = 10
) -> list[str]:
    """Return a user's latest n venue IDs in chronological order."""

    if n < 0:
        raise ValueError("n must be non-negative")

    user_df = df[df["user_id"].astype(str) == str(user_id)].sort_values("ts")

    if n == 0:
        return []

    return user_df["venue_id"].astype(str).tail(n).tolist()