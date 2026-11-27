# Predicting User's Next Location

Predicts the next venue a user will visit, based on their past Foursquare check-ins.
A FastAPI backend serves the predictions, a Streamlit page lets you try them,
and Supabase (Postgres) stores logs and predictions.

## What it does

- Loads and cleans Foursquare check-ins (New York and Tokyo).
- Splits each user's history by time (earliest 80% for training, latest 20% for testing).
- Predicts the top-k next venues with one of two models:
  - `baseline`: the user's most visited venues, falling back to the most popular venues overall.
  - `markov`: a Markov model over venue transitions, falling back to the baseline for unseen history.
- Exposes the predictions through `POST /predict` and a Streamlit UI.
- Logs events and saves predictions in Supabase.

## Team and branches

| Member | Role | Folders | Branch |
|---|---|---|---|
| M1 | Repo lead, API and integration | `src/api/`, `config.yaml`, `README.md`, `requirements.txt` | `m1-api` |
| M2 | Data pipeline | `src/data/`, `data/` | `m2-data` |
| M3 | Models and evaluation | `src/models/` | `m3-models` |
| M4 | UI and Supabase | `ui/`, `src/db/`, `db/schema.sql` | `m4-ui-db` |
| M5 | LLD, tests and report | `docs/`, `tests/` | `m5-docs` |

Rules: edit only your own folders, pull before push, never commit `.env` or keys.
Only M1 merges into `main`.

## Requirements

- Python 3.10 or newer
- Libraries: pandas, numpy, scikit-learn, fastapi, uvicorn, streamlit, supabase, requests, pyyaml, pytest, httpx

## Setup

```bash
git clone https://github.com/adithya5693a/predicting_users_next_location.git
cd predicting_users_next_location

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then fill in your Supabase values
```

`.env` needs two values (never commit this file):

```
SUPABASE_URL=
SUPABASE_KEY=
```

To create the database tables, run `db/schema.sql` in the Supabase SQL editor.

## Dataset

Foursquare NYC and Tokyo check-in dataset:
https://www.kaggle.com/datasets/chetanism/foursquare-nyc-and-tokyo-checkin-dataset

The raw dataset is not stored in this repo (it is ignored through `.gitignore`).
Only a small sample, `data/sample/checkins_sample.csv`, is committed, and the API
reads it by default through the `data_path` setting in `config.yaml`.

Check-in columns: `user_id`, `venue_id`, `category`, `lat`, `lon`, `ts` (UTC).

## Run the API

From the repo root:

```bash
uvicorn src.api.main:app --port 8000
```

The models are trained once when the API starts. The API then runs at http://localhost:8000.
Interactive docs: http://localhost:8000/docs

### Endpoints

`GET /health` returns `{"status": "ok"}`.

`POST /predict`

| Field | Type | Rule |
|---|---|---|
| `user_id` | string | required, not empty |
| `model` | string | `baseline` or `markov` (default `baseline`) |
| `k` | integer | 1 to 10 (default 5) |

Response fields: `user_id`, `model`, `predictions` (list of venue ids, best first), `latency_ms`.

Invalid input returns HTTP 400 with a `detail` message (empty `user_id`, unknown model, or `k` out of range).
A user with no history gets the popular-venue fallback instead of an error.

### Example calls

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_01", "model": "markov", "k": 3}'
```

Example response:

```json
{"user_id": "user_01", "model": "markov", "predictions": ["venue_21", "venue_10", "venue_14"], "latency_ms": 0.54}
```

## Run the UI

Start the API first, then in a second terminal:

```bash
streamlit run ui/app.py
```

Enter a user id, pick a model and k, and click Predict.

## Configuration (`config.yaml`)

| Key | Value | Meaning |
|---|---|---|
| `markov_order` | 1 | Order of the Markov model |
| `history_len` | 10 | Number of recent venues used as history |
| `train_frac` | 0.8 | Share of each user's check-ins used for training |
| `seed` | 42 | Random seed |
| `top_k` | 5 | Default number of predictions |
| `api_url` | http://localhost:8000 | API address used by the UI |
| `data_path` | data/sample/checkins_sample.csv | Check-in file the API loads |

## Run the tests

```bash
pytest
```

## Project structure

```
src/api/       FastAPI app (M1)
src/data/      Data loader and time split (M2)
src/models/    Baseline and Markov models, evaluation (M3)
src/db/        Supabase client (M4)
ui/            Streamlit page (M4)
db/            schema.sql (M4)
data/sample/   Small sample CSV (M2)
docs/          LLD and report (M5)
tests/         Unit tests (M5)
```
