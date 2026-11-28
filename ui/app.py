"""Streamlit page for "Predicting User's Next Location" (Member 4).

Run from the repo root:
    streamlit run ui/app.py

Check the helper functions (no browser needed):
    python -m doctest -v ui/app.py

The page has a user_id box (required), a model dropdown (baseline or markov),
a k input (1 to 10, default 5) and a Predict button. The button calls
POST {api_url}/predict and shows the predictions as a table.
"""

import random
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
import yaml


# Make "src" importable when Streamlit runs this file from the ui/ folder.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
    
from src.db.supabase_client import log_event


# False = call the real API (use this when you push).
# Set it to True only to test the page while M1's API is not running.
USE_FAKE_RESPONSE = False

DEFAULT_API_URL = "http://localhost:8000"  # same value as api_url in config.yaml
MODELS = ["baseline", "markov"]


def get_api_url() -> str:
    """Read api_url from config.yaml in the repo root (falls back to the contract default).

    >>> get_api_url().startswith("http")
    True
    """
    try:
        with open(_ROOT / "config.yaml", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        return str(config.get("api_url", DEFAULT_API_URL)).rstrip("/")
    except Exception:
        return DEFAULT_API_URL


def validate_inputs(user_id: str, k) -> str | None:
    """Client-side checks. Returns an error message, or None if the inputs are fine.

    >>> validate_inputs("", 5)
    'Enter a user ID.'
    >>> validate_inputs("   ", 5)
    'Enter a user ID.'
    >>> validate_inputs("u1", 0)
    'k must be a whole number from 1 to 10.'
    >>> validate_inputs("u1", 11)
    'k must be a whole number from 1 to 10.'
    >>> validate_inputs("u1", 5) is None
    True
    """
    if not user_id or not str(user_id).strip():
        return "Enter a user ID."
    try:
        k_ok = int(k) == k and 1 <= int(k) <= 10
    except (TypeError, ValueError):
        k_ok = False
    if not k_ok:
        return "k must be a whole number from 1 to 10."
    return None


def fake_predict(user_id: str, model: str, k: int) -> dict:
    """Fake /predict response in the contract format (used until M1's API is ready).

    >>> r = fake_predict("u1", "baseline", 3)
    >>> sorted(r.keys())
    ['latency_ms', 'model', 'predictions', 'user_id']
    >>> len(r["predictions"])
    3
    """
    venues = [f"fake_venue_{i:03d}" for i in range(1, 11)]
    return {
        "user_id": user_id,
        "model": model,
        "predictions": venues[: int(k)],
        "latency_ms": round(random.uniform(5, 30), 1),
    }


def call_predict_api(user_id: str, model: str, k: int, use_fake: bool | None = None) -> dict:
    """POST {api_url}/predict and return the response JSON.

    Raises RuntimeError with a clear message if the call fails.
    use_fake=True (or USE_FAKE_RESPONSE = True) returns fake_predict(...) instead.

    >>> call_predict_api("u1", "markov", 2, use_fake=True)["predictions"]
    ['fake_venue_001', 'fake_venue_002']
    """
    if use_fake is None:
        use_fake = USE_FAKE_RESPONSE
    if use_fake:
        return fake_predict(user_id, model, k)

    url = f"{get_api_url()}/predict"
    try:
        resp = requests.post(
            url, json={"user_id": user_id, "model": model, "k": int(k)}, timeout=15
        )
    except requests.exceptions.ConnectionError:
        raise RuntimeError(f"Cannot reach the API at {url}. Start the API and try again.")
    except requests.exceptions.Timeout:
        raise RuntimeError("The API took too long to respond. Try again.")
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Request failed: {exc}")

    if resp.status_code == 400:
        try:
            detail = resp.json().get("detail", "Invalid input.")
        except ValueError:
            detail = "Invalid input."
        raise RuntimeError(f"The API rejected the request: {detail}")
    if resp.status_code != 200:
        raise RuntimeError(f"The API returned an error (status {resp.status_code}).")
    try:
        data = resp.json()
    except ValueError:
        raise RuntimeError("The API returned a response that is not valid JSON.")
    if "predictions" not in data:
        raise RuntimeError("The API response has no 'predictions' field.")
    return data


@st.cache_data
def load_venue_lookup() -> pd.DataFrame:
    """Load venue details from the check-in CSV configured in config.yaml."""
    config_path = _ROOT / "config.yaml"

    try:
        with open(config_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}

        data_path = Path(config["data_path"])
        if not data_path.is_absolute():
            data_path = _ROOT / data_path

        checkins = pd.read_csv(data_path)

        lookup = checkins[["venue_id", "category", "lat", "lon"]].copy()
        lookup["venue_id"] = lookup["venue_id"].astype(str)

        return lookup.drop_duplicates(subset="venue_id").reset_index(drop=True)

    except (OSError, KeyError, ValueError, TypeError):
        return pd.DataFrame(columns=["venue_id", "category", "lat", "lon"])


def predictions_table(
    predictions: list,
    venue_lookup: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Create a ranked prediction table with venue details.

    >>> list(predictions_table(["a", "b"]).columns)
    ['rank', 'category', 'lat', 'lon', 'venue_id']
    >>> predictions_table(["a"]).loc[0, "venue_id"]
    'a'
    >>> predictions_table(["a"]).loc[0, "category"] == ""
    True
    """
    table = pd.DataFrame({
        "rank": range(1, len(predictions) + 1),
        "venue_id": [str(venue_id) for venue_id in predictions]
    })

    if venue_lookup is not None and not venue_lookup.empty:
        table = table.merge(venue_lookup, on="venue_id", how="left")

    for column in ["category", "lat", "lon"]:
        if column not in table.columns:
            table[column] = ""

    return table[["rank", "category", "lat", "lon", "venue_id"]].fillna("")


def show_prediction_map(table: pd.DataFrame) -> None:
    """Display predicted venues with valid coordinates on a map."""
    map_data = table[["lat", "lon"]].copy()

    map_data["lat"] = pd.to_numeric(map_data["lat"], errors="coerce")
    map_data["lon"] = pd.to_numeric(map_data["lon"], errors="coerce")
    map_data = map_data.dropna()

    if not map_data.empty:
        st.map(map_data)
    else:
        st.caption("No map locations available for these predictions.")
    

def load_metrics() -> pd.DataFrame | None:
    """Load model accuracy metrics from the JSON file."""
    import json

    metrics_path = _ROOT / "models" / "metrics.json"

    if not metrics_path.exists():
        return None

    try:
        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)

        return pd.DataFrame([
            {
                "Model": "Baseline",
                "Top-1 Accuracy": f"{metrics['baseline']['top1'] * 100:.2f}%",
                "Top-5 Accuracy": f"{metrics['baseline']['top5'] * 100:.2f}%",
            },
            {
                "Model": "Markov",
                "Top-1 Accuracy": f"{metrics['markov']['top1'] * 100:.2f}%",
                "Top-5 Accuracy": f"{metrics['markov']['top5'] * 100:.2f}%",
            },
        ])

    except (OSError, ValueError, KeyError, TypeError):
        return None


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="Next location prediction")
    st.title("Predict the next venue")
    st.write(
        "Enter a user and choose a model to see the venues "
        "they are most likely to visit next."
    )

    predict_tab, accuracy_tab, compare_tab, how_tab = st.tabs([
        "Predict",
        "Accuracy",
        "Compare Models",
        "How It Works"
    ])
    venue_lookup = load_venue_lookup()

    # Log UI opening once per browser session.
    if "ui_opened_logged" not in st.session_state:
        log_event("ui_opened", {"source": "streamlit"})
        st.session_state["ui_opened_logged"] = True

    # PREDICT TAB
    with predict_tab:
        user_id = st.text_input("User ID", key="predict_user")
        model = st.selectbox("Model", MODELS, key="predict_model")
        k = st.number_input(
            "Number of predictions (k)",
            min_value=1,
            max_value=10,
            value=5,
            step=1,
            key="predict_k"
        )

        if USE_FAKE_RESPONSE:
            st.caption("Showing fake results because the API is not connected yet.")

        if st.button("Predict"):
            log_event("predict_clicked", {"source": "streamlit"})

            user_id = user_id.strip()
            error = validate_inputs(user_id, k)

            if error:
                st.error(error)
            else:
                try:
                    result = call_predict_api(user_id, model, int(k))
                    st.success(
                        f"Top {len(result['predictions'])} venues for "
                        f"user {result.get('user_id', user_id)} "
                        f"({result.get('model', model)} model)"
                    )
                    prediction_df = predictions_table(result["predictions"], venue_lookup)

                    st.dataframe(prediction_df, hide_index=True)

                    show_prediction_map(prediction_df)
                    

                    if "latency_ms" in result:
                        st.caption(f"Response time: {result['latency_ms']} ms")

                except RuntimeError as exc:
                    st.error(str(exc))


    # ACCURACY TAB
    with accuracy_tab:
        st.subheader("Model Accuracy")

        metrics = load_metrics()

        if metrics is None:
            st.info(
                "The models/metrics.json file is missing or could not be read."
            )
        else:
            st.dataframe(metrics, hide_index=True)


    # COMPARE MODELS TAB
    with compare_tab:
        st.subheader("Compare Baseline and Markov")

        compare_user = st.text_input("User ID", key="compare_user")
        compare_k = st.number_input(
            "Number of predictions (k)",
            min_value=1,
            max_value=10,
            value=5,
            step=1,
            key="compare_k"
        )

        if st.button("Compare Models"):
            log_event(
                "predict_clicked",
                {"source": "streamlit", "action": "compare_models"}
            )

            compare_user = compare_user.strip()
            error = validate_inputs(compare_user, compare_k)

            if error:
                st.error(error)
            else:
                try:
                    baseline_result = call_predict_api(
                        compare_user, "baseline", int(compare_k)
                    )
                    markov_result = call_predict_api(
                        compare_user, "markov", int(compare_k)
                    )

                    col1, col2 = st.columns(2)

                    with col1:
                        st.write("**Baseline Predictions**")
                        baseline_table = predictions_table(
                            baseline_result["predictions"], venue_lookup
                        )

                        st.dataframe(baseline_table, hide_index=True)

                        show_prediction_map(baseline_table)

                    with col2:
                        st.write("**Markov Predictions**")
                        markov_table = predictions_table(
                            markov_result["predictions"], venue_lookup
                        )

                        st.dataframe(markov_table, hide_index=True)

                        show_prediction_map(markov_table)
                except RuntimeError as exc:
                    st.error(str(exc))

    # HOW IT WORKS TAB
    with how_tab:
        st.subheader("How the Prediction Works")

        st.markdown("""
        **1. Baseline Model**

        - Finds the venues most frequently visited by the user.
        - If needed, it uses popular venues as recommendations.
        - Returns the top-k venues.

        **2. Markov Model**

        - Studies transitions from one venue to the next.
        - Uses previous venue visits to predict the next venue.
        - Falls back to the baseline model when transition data is unavailable.
        """)


if __name__ == "__main__":
    main()
    