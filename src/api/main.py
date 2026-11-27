"""FastAPI app for predicting a user's next venue (Member 1).

Step 3: GET /health and POST /predict input validation only.
The data loader, model and database calls are connected in Step 4.

Run:
    uvicorn src.api.main:app --port 8000
Example:
    curl http://localhost:8000/health
    curl -X POST http://localhost:8000/predict \
         -H "Content-Type: application/json" \
         -d '{"user_id": "u1", "model": "baseline", "k": 5}'
"""
import time
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"
VALID_MODELS = ("baseline", "markov")
K_MIN, K_MAX = 1, 10


def load_config() -> dict:
    """Read config.yaml from the repo root and return it as a dict.

    Example:
        load_config()["top_k"]  # 5
    """
    with open(CONFIG_PATH, "r") as f:
        return yaml.safe_load(f)


CONFIG = load_config()

app = FastAPI(title="Predicting User's Next Location")


class PredictRequest(BaseModel):
    """Body of POST /predict: user_id, model (default baseline), k (default top_k)."""

    user_id: str
    model: str = "baseline"
    k: int = CONFIG["top_k"]


def validate_request(req: PredictRequest) -> None:
    """Raise HTTPException(400) if user_id, model or k is invalid.

    Example:
        validate_request(PredictRequest(user_id="", k=5))  # raises 400
    """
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
    """Return {"status": "ok"}.

    Example:
        curl http://localhost:8000/health
    """
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    """Validate the request and return user_id, model, predictions, latency_ms.

    Step 3: predictions is an empty list. Step 4 connects M2, M3 and M4.

    Example:
        curl -X POST http://localhost:8000/predict \
             -H "Content-Type: application/json" -d '{"user_id": "u1"}'
    """
    start = time.perf_counter()
    validate_request(req)
    predictions: list[str] = []  # Step 4: filled by M3 model
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "user_id": req.user_id,
        "model": req.model,
        "predictions": predictions,
        "latency_ms": latency_ms,
    }
