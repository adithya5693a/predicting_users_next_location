# Predicting User's Next Location

Predicts the next venue a user is likely to visit, based on their past Foursquare check-ins.

- **Models:** Baseline (most visited venues) and Markov (venue-to-venue transitions)
- **Backend:** FastAPI (`POST /predict`, `GET /health`)
- **Front end:** Streamlit web page with predictions, a map, accuracy results and a model comparison
- **Database:** Supabase (PostgreSQL) for logs and saved predictions (optional when running locally)

## What it does

- Loads and cleans Foursquare check-ins (New York).
- Splits each user's history by time: the earliest 80% trains the models, the latest 20% tests them.
- Predicts the top-k next venues with one of two models:
  - `baseline`: the venues in the user's recent history ranked by visit count, then the most popular venues overall.
  - `markov`: learns "after venue A, users go to venue B" from the training data, and falls back to the baseline for unseen history.
- Serves the predictions through `POST /predict` and a Streamlit web page.
- Logs events and saves predictions in Supabase.

---

## Run it step by step

**You need:** Python 3.10 or newer, and Git. No database keys and no dataset download are needed, because a small sample file is included in the repository.

### Step 1. Download the project

```bash
git clone https://github.com/adithya5693a/predicting_users_next_location.git
cd predicting_users_next_location
```

### Step 2. Create a virtual environment and install the libraries

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (Command Prompt):

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The prompt now starts with `(.venv)`. Do this activation again in every new terminal you open for this project.

### Step 3. Run the automated tests

```bash
pytest
```

Expected result: **13 passed**.

### Step 4. Start the API (Terminal 1)

```bash
uvicorn src.api.main:app --port 8000
```

Wait for `Application startup complete.` and leave this terminal running. The models are trained once at startup.

Without database keys you will see this line. It is normal and the API still works:

```
SUPABASE_URL, SUPABASE_KEY, or SUPABASE_SECRET_KEY is missing; skipping database write.
```

### Step 5. Check the API (Terminal 2)

Open a **second** terminal, go to the project folder, and activate the environment (`source .venv/bin/activate`, or `.venv\Scripts\activate` on Windows).

```bash
curl http://localhost:8000/health
```

Expected: `{"status":"ok"}`

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"user_id":"user_01","model":"markov","k":3}'
```

Expected: JSON with `user_id`, `model`, `predictions` (3 venue IDs) and `latency_ms`.

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"user_id":"","k":3}'
```

Expected: HTTP 400 and `{"detail":"user_id must not be empty"}`

> **Windows note:** the single-quoted `curl` commands above work on macOS, Linux and Git Bash. In Command Prompt, skip them and instead open **http://localhost:8000/docs** in a browser, where you can try `/health` and `/predict` with the "Try it out" button.

### Step 6. Start the web page (Terminal 2)

Keep the API running, then:

```bash
python -m streamlit run ui/app.py
```

The page opens at **http://localhost:8501**. If Streamlit asks for an email address, press Enter to skip.

### Step 7. Try the web page

The sample file contains the users `user_01` to `user_10`.

| Tab | What to do | What you should see |
|---|---|---|
| **Predict** | User ID `user_01`, model `markov`, k `5`, click **Predict** | A table with rank, category, coordinates and venue ID, and a map |
| **Predict** | Leave User ID empty and click **Predict** | A red message: "Enter a user ID." |
| **Predict** | User ID `nobody`, click **Predict** | The most popular venues (fallback for a user with no history) |
| **Compare Models** | User ID `user_01`, click **Compare Models** | Baseline and Markov results side by side |
| **Accuracy** | Open the tab | Top-1 and top-5 accuracy of both models |
| **How It Works** | Open the tab | A short explanation of both models |

To stop everything, press `Ctrl+C` in both terminals.

### One-terminal option (macOS / Linux)

If you prefer a single terminal, after Step 3:

```bash
uvicorn src.api.main:app --port 8000 &
sleep 5
python -m streamlit run ui/app.py
```

Stop with `Ctrl+C`, then run `pkill -f "uvicorn src.api.main"` to stop the API in the background.

---

## Optional A: run on the full NYC dataset

The quick start uses a 200-row sample. The accuracy results come from the full Foursquare NYC data (227,428 check-ins, 1,083 users, 38,333 venues). The full file is **not** stored in this repository because of its size.

1. Get the cleaned file `nyc_cleaned.csv` from the team. It has the columns `user_id, venue_id, category, lat, lon, ts`.
2. Save it as `data/raw/checkins_nyc.csv` (the `data/raw/` folder is ignored by Git).
3. In `config.yaml`, change the last line to:
   ```yaml
   data_path: data/raw/checkins_nyc.csv
   ```
4. Restart the API and the web page. User IDs are now plain numbers such as `1`, `293` or `185`.

## Optional B: connect Supabase (logging)

Without keys the application still runs and only skips the database writes. To log to Supabase:

1. Create a Supabase project and run `db/schema.sql` in its SQL editor. It creates 5 tables: `users`, `venues`, `check_ins`, `predictions`, `access_logs`.
2. Copy the example file and fill in your values:
   ```bash
   cp .env.example .env
   ```
   ```
   SUPABASE_URL=your-project-url
   SUPABASE_KEY=your-key
   ```
3. Restart the API and the web page. Each prediction adds a row to `predictions` and `access_logs`, and the page adds `ui_opened` and `predict_clicked` events.

Never commit `.env`. It is already listed in `.gitignore`.

---

## Dataset

Foursquare NYC and Tokyo check-in dataset (only New York is used):
https://www.kaggle.com/datasets/chetanism/foursquare-nyc-and-tokyo-checkin-dataset

The raw dataset is not stored in this repo. Only a small sample, `data/sample/checkins_sample.csv`, is committed, and the application reads it by default through `data_path` in `config.yaml`.

Check-in columns: `user_id`, `venue_id`, `category`, `lat`, `lon`, `ts` (UTC).

## Results

Full NYC data with a time-based split: 181,492 training check-ins and 45,936 test check-ins.

| Model | Top-1 accuracy | Top-5 accuracy |
|---|---|---|
| Baseline | 12.73% | 30.14% |
| Markov | 11.27% | 26.67% |

The saved numbers are in `models/metrics.json` and are shown in the Accuracy tab.

## How it works

1. **Load and clean** the check-ins (UTC timestamps, drop invalid rows).
2. **Split per user:** each user's earliest 80% of check-ins train the models and the latest 20% test them.
3. **Baseline:** ranks the venues in the user's recent history by visit count, then fills the remaining places with the most popular venues overall.
4. **Markov:** predicts from the last venue using transition counts. If the history was never seen, it uses the baseline.
5. **API:** both models are trained once at startup and reused for every request.
6. **Web page:** calls `POST /predict`, then shows the venues, their categories and coordinates, and a map.

## API reference

`GET /health` returns `{"status": "ok"}`.

`POST /predict`

| Field | Type | Rule |
|---|---|---|
| `user_id` | string | required, not empty |
| `model` | string | `baseline` or `markov` (default `baseline`) |
| `k` | integer | 1 to 10 (default 5) |

Response fields: `user_id`, `model`, `predictions` (venue IDs, best first), `latency_ms`.

Invalid input returns HTTP 400 with a `detail` message (empty `user_id`, unknown model, or `k` out of range). A user with no history gets the popular-venue fallback instead of an error.

Example response:

```json
{"user_id": "user_01", "model": "markov", "predictions": ["venue_21", "venue_10", "venue_14"], "latency_ms": 2.57}
```

Interactive documentation: http://localhost:8000/docs

## Configuration (`config.yaml`)

| Key | Value | Meaning |
|---|---|---|
| `markov_order` | 1 | Order of the Markov model |
| `history_len` | 10 | Number of recent venues used as history |
| `train_frac` | 0.8 | Share of each user's check-ins used for training |
| `seed` | 42 | Random seed |
| `top_k` | 5 | Default number of predictions |
| `api_url` | http://localhost:8000 | API address used by the web page |
| `data_path` | data/sample/checkins_sample.csv | Check-in file the API and web page load |

## Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit: command not found` or `uvicorn: command not found` | Activate the environment first (`source .venv/bin/activate`) and use `python -m streamlit run ui/app.py` |
| `ModuleNotFoundError: No module named 'src'` | Run the commands from the repository root folder |
| `Address already in use` (port 8000) | Stop the other program, or start the API with `--port 8001` and set `api_url` in `config.yaml` to match |
| The web page cannot reach the API | Start the API first (Step 4) and keep that terminal open |
| `FileNotFoundError` for the data file | Check `data_path` in `config.yaml`; the default is `data/sample/checkins_sample.csv` |
| `SUPABASE_... is missing` message | Normal without keys; it does not stop the application |
| A user ID gives the same list for both models | The ID does not exist in the data, so both models return the popular venues. Use `user_01` to `user_10` on the sample |

## Project structure

```
src/api/       FastAPI application
src/data/      Data loader, time split, user history
src/models/    Baseline and Markov models, evaluation
src/db/        Supabase client (logging and saved predictions)
ui/            Streamlit web page
db/            schema.sql (database tables)
data/sample/   Small sample check-in file
models/        Saved accuracy results (metrics.json)
docs/          Low Level Design document and report
tests/         Automated tests (13)
```

## Team and branches

| Name | USN |
|---|---|
| Adithya M (Team Leader) | 1WN25CS017 |
| Aditi Gooty | 1WN25CS018 |
| Aditya | 1WN25CS019 |
| Aditya Anil Hattikal | 1WN25CS020 |
| Aditya B Karidyavannavar | 1WN25CS021 |

| Area | Folders | Branch |
|---|---|---|
| Repository, API and integration | `src/api/`, `config.yaml`, `README.md`, `requirements.txt` | `m1-api` |
| Data pipeline | `src/data/`, `data/` | `m2-data` |
| Models and evaluation | `src/models/`, `models/` | `m3-models` |
| UI and Supabase | `ui/`, `src/db/`, `db/` | `m4-ui-db` |
| Documentation and tests | `docs/`, `tests/` | `m5-docs` |

Team rules: each member edits only their own folders, pulls before pushing, and never commits `.env` or keys. Only the team leader merges into `main`.
