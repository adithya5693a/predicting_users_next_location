"""FastAPI app for predicting a user's next venue (Member 1).

Run:
    uvicorn src.api.main:app --port 8000
Example:
    curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
         -d '{"user_id": "user_01", "model": "markov", "k": 5}'
"""
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.data.loader import get_user_history, load_checkins, time_split
from src.models import get_model

logger = logging.getLogger("api")

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config.yaml"
VALID_MODELS = ("baseline", "markov")
K_MIN, K_MAX = 1, 10

# M4's real database functions. If they are missing or fail to import,
# use no-op placeholders so the API still runs.
try:
    from src.db.supabase_client import log_event, save_prediction
except Exception as exc:  # ImportError or a setup error inside M4's module
    logger.warning("M4 db module not available (%s); using placeholders", exc)

    def log_event(event_type: str, payload: dict) -> None:
        logger.info("log_event placeholder: %s %s", event_type, payload)

    def save_prediction(user_id, model, predictions) -> None:
        logger.info("save_prediction placeholder: %s %s %s", user_id, model, predictions)


def load_config() -> dict:
    """Read config.yaml from the repo root and return it as a dict."""
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


CONFIG = load_config()
DATA_PATH = ROOT / CONFIG.get("data_path", "data/sample/checkins_sample.csv")

# Data and fitted models, built once and reused by every request.
_state: dict = {"df": None, "models": {}}
_lock = threading.Lock()


def ensure_ready() -> None:
    """Load data and fit every model once. Later calls do nothing.

    Runs at startup, and lazily on the first /predict if startup was skipped
    (for example when tests use TestClient without a context manager).
    """
    if _state["models"]:
        return
    with _lock:
        if _state["models"]:
            return
        df = load_checkins(DATA_PATH)
        train_df, _ = time_split(df, CONFIG["train_frac"])
        models = {}
        for name in VALID_MODELS:
            model = get_model(name)
            model.fit(train_df)
            models[name] = model
        _state["df"] = df
        _state["models"] = models  # set last so a half-built state is never used


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Fit the models once when the API starts."""
    ensure_ready()
    yield


app = FastAPI(title="Predicting User's Next Location", lifespan=lifespan)


class PredictRequest(BaseModel):
    """Body of POST /predict: user_id, model (default baseline), k (default top_k)."""

    user_id: str
    model: str = "baseline"
    k: int = CONFIG["top_k"]


def validate_request(req: PredictRequest) -> None:
    """Raise HTTPException(400) if user_id, model or k is invalid."""
    if not req.user_id or not req.user_id.strip():
        raise HTTPException(status_code=400, detail="user_id must not be empty")
    if req.model not in VALID_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"unknown model '{req.model}'; use baseline or markov",
        )
    if not (K_MIN <= req.k <= K_MAX):
        raise HTTPException(status_code=400, detail="k must be between 1 and 10")


@app.exception_handler(RequestValidationError)
async def bad_body_handler(request: Request, exc: RequestValidationError):
    """Return 400 (not FastAPI's default 422) with a clear detail message."""
    first = exc.errors()[0]
    field = ".".join(str(p) for p in first["loc"] if p != "body")
    return JSONResponse(
        status_code=400,
        content={"detail": f"invalid request: {field}: {first['msg']}"},
    )


@app.get("/health")
def health() -> dict:
    """Return {"status": "ok"}."""
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    """Validate, predict with the cached model, log, and return the result.

    Returns user_id, model, predictions (venue_ids) and latency_ms.
    """
    start = time.perf_counter()
    validate_request(req)
    ensure_ready()

    user_id = req.user_id.strip()
    history = get_user_history(_state["df"], user_id, n=CONFIG["history_len"])
    try:
        predictions = _state["models"][req.model].predict_topk(history, k=req.k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    # Database problems must never break the API.
    try:
        log_event("predict_called", {"user_id": user_id, "model": req.model, "k": req.k})
        save_prediction(user_id, req.model, predictions)
    except Exception as exc:
        logger.warning("db logging failed: %s", exc)

    return {
        "user_id": req.user_id,
        "model": req.model,
        "predictions": predictions,
        "latency_ms": latency_ms,
    }
