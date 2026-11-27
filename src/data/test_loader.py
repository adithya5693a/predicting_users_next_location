from src.data.loader import load_checkins, time_split, get_user_history

SAMPLE_PATH = "data/sample/checkins_sample.csv"


def test_load_checkins():
    df = load_checkins(SAMPLE_PATH)
    assert list(df.columns) == ["user_id", "venue_id", "category", "lat", "lon", "ts"]
    assert df.isnull().sum().sum() == 0


def test_time_split():
    df = load_checkins(SAMPLE_PATH)
    train_df, test_df = time_split(df)
    assert len(train_df) > 0
    assert len(test_df) > 0


def test_get_user_history():
    df = load_checkins(SAMPLE_PATH)
    user_id = df["user_id"].iloc[0]
    history = get_user_history(df, user_id, n=5)
    assert len(history) <= 5