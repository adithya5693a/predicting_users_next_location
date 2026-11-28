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


def predictions_table(predictions: list) -> pd.DataFrame:
    """Turn a list of venue_ids into a table with rank 1, 2, 3 ... and venue_id.

    >>> predictions_table(["a", "b"]).to_dict("records")
    [{'rank': 1, 'venue_id': 'a'}, {'rank': 2, 'venue_id': 'b'}]
    """
    return pd.DataFrame(
        {"rank": range(1, len(predictions) + 1), "venue_id": list(predictions)}
    )


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="Next location prediction")
    st.title("Predict the next venue")
    st.write("Enter a user and choose a model to see the venues they are most likely to visit next.")

    # Log "ui_opened" once per browser session, not on every rerun.
    

    user_id = st.text_input("User ID")
    model = st.selectbox("Model", MODELS)
    k = st.number_input("Number of predictions (k)", min_value=1, max_value=10, value=5, step=1)

    if USE_FAKE_RESPONSE:
        st.caption("Showing fake results because the API is not connected yet.")

    if st.button("Predict"):
        user_id = user_id.strip()
        

        error = validate_inputs(user_id, k)
        if error:
            st.error(error)
            return
        try:
            result = call_predict_api(user_id, model, int(k))
        except RuntimeError as exc:
            st.error(str(exc))
            return

        st.success(f"Top {len(result['predictions'])} venues for user {result.get('user_id', user_id)} ({result.get('model', model)} model)")
        st.dataframe(predictions_table(result["predictions"]), hide_index=True)
        if "latency_ms" in result:
            st.caption(f"Response time: {result['latency_ms']} ms")


if __name__ == "__main__":
    main()
