"""Supabase helpers (Member 4).

Functions (exact signatures from the shared contract):
    log_event(event_type: str, payload: dict) -> None
    save_prediction(user_id, model, predictions) -> None

SUPABASE_URL and SUPABASE_KEY are read from the environment or from a .env
file in the repo root. Never put keys in code and never commit .env.

Every database call is wrapped in try/except, so a database problem (missing
keys, no internet, table missing) only prints a warning and never crashes the API.

Example run (from the repo root):
    python -m src.db.supabase_client
"""

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
_client = None  # created on first use


def _load_env_file(path: Path = _ENV_PATH) -> None:
    """Read KEY=VALUE lines from a .env file into os.environ.

    Values already set in the environment are not overwritten. A missing
    file is fine and does nothing.
    """
    try:
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))
    except Exception as exc:  # never crash because of .env problems
        logger.warning("Could not read .env: %s", exc)


def _get_client():
    """Return a cached Supabase client, or None if keys are missing or setup fails."""
    global _client
    if _client is not None:
        return _client
    _load_env_file()
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY") or os.environ.get("SUPABASE_SECRET_KEY")

    if not url or not key:
        logger.warning(
            "SUPABASE_URL, SUPABASE_KEY, or SUPABASE_SECRET_KEY is missing; "
            "skipping database write."
        )
        return None
    try:
        from supabase import create_client

        _client = create_client(url, key)
        return _client
    except Exception as exc:
        logger.warning("Could not create Supabase client: %s", exc)
        return None


def log_event(event_type: str, payload: dict) -> None:
    """Insert one row into the access_logs table.

    Never raises. On any database error it logs a warning and returns None.

    Example:
        >>> log_event("ui_opened", {"source": "streamlit"})
    """
    try:
        client = _get_client()
        if client is None:
            return None
        client.table("access_logs").insert(
            {"event_type": event_type, "payload": payload}
        ).execute()
    except Exception as exc:
        logger.warning("log_event failed: %s", exc)
    return None


def save_prediction(user_id, model, predictions) -> None:
    """Insert one row into the predictions table (predictions go in the topk column).

    predictions is the list of predicted venue_ids, best first.
    Never raises. On any database error it logs a warning and returns None.

    Example:
        >>> save_prediction("u1", "baseline", ["v1", "v2", "v3"])
    """
    try:
        client = _get_client()
        if client is None:
            return None
        client.table("predictions").insert(
            {"user_id": str(user_id), "model": model, "topk": list(predictions)}
        ).execute()
    except Exception as exc:
        logger.warning("save_prediction failed: %s", exc)
    return None


if __name__ == "__main__":
    # Example run. Without keys this prints warnings and exits normally.
    logging.basicConfig(level=logging.INFO)
    print("Calling log_event ...")
    print("log_event returned:", log_event("example_run", {"note": "hello from supabase_client"}))
    print("Calling save_prediction ...")
    print("save_prediction returned:", save_prediction("example_user", "baseline", ["v1", "v2", "v3"]))
    print("Done. Both calls returned None and did not crash.")