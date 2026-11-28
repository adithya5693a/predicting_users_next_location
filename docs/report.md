# Project Report: Predicting User's Next Location

## 1. Introduction
The project predicts a user's likely next venue from historical check-in records. It includes a popularity-based baseline model and a Markov model that uses transitions between previously visited venues. A FastAPI service exposes predictions, while a Streamlit interface allows users to request and view ranked recommendations.

## 2. System Overview
The system consists of:
- **Data loader:** reads and validates check-in CSV data, cleans fields, parses timestamps as UTC, and sorts records.
- **Data split:** creates chronological per-user training and testing partitions to prevent future-data leakage.
- **Recommendation models:** baseline popularity/history ranking and Markov transition-based prediction.
- **Evaluation:** computes top-1 and top-5 recommendation accuracy.
- **API:** FastAPI endpoints for health checks and predictions.
- **UI:** Streamlit interface for user ID, model selection, recommendation count, and ranked results.
- **Database helpers:** optional Supabase logging and prediction persistence.

## 3. Data Contract
The check-in dataset uses these required columns:

| Column | Type | Description |
|---|---|---|
| `user_id` | string | User identifier |
| `venue_id` | string | Visited venue identifier |
| `category` | string | Venue category |
| `lat` | float | Latitude |
| `lon` | float | Longitude |
| `ts` | UTC datetime | Check-in timestamp |

The loader validates the required columns, trims identifier/category strings, converts coordinates to numeric values, parses timestamps as UTC, removes missing or invalid-coordinate rows, and sorts by user and time.

## 4. Model Design
### 4.1 Baseline
The baseline ranks venues using a user's observed history and uses global venue popularity as a fallback.

### 4.2 Markov
The Markov model learns venue transition counts using the configured preceding-venue state. When the state is unseen or insufficient, it falls back to the baseline model and fills the requested recommendation list as needed.

## 5. Model Evaluation Results
The evaluation results supplied by Member 3 are:

| Model | Top-1 accuracy | Top-5 accuracy |
|---|---:|---:|
| Baseline | 0.1272857889 (12.73%) | 0.3013758272 (30.14%) |
| Markov | 0.1127438175 (11.27%) | 0.2666971439 (26.67%) |

**Observation:** On this evaluation run, the baseline model performs better than the Markov model at both top-1 and top-5. The baseline exceeds Markov by approximately 1.45 percentage points at top-1 and 3.47 percentage points at top-5. These values describe the supplied evaluation run and should not be generalized beyond its dataset and split.

## 6. API and User Interface
- `GET /health` provides an API health check.
- `POST /predict` accepts `user_id`, `model` (`baseline` or `markov`), and `k`.
- The API validates the request and returns the user ID, selected model, ranked predictions, and latency.
- The Streamlit UI collects the inputs, calls the API, and displays the ranked venue IDs and latency.

The configured API URL is `http://localhost:8000`. The UI uses the API rather than independently fitting models.

## 7. Configuration
| Key | Value | Purpose |
|---|---|---|
| `markov_order` | `1` | Number of preceding venues used for Markov state |
| `history_len` | `10` | Recent history length |
| `train_frac` | `0.8` | Chronological training fraction |
| `seed` | `42` | Random seed |
| `top_k` | `5` | Default recommendation count |
| `api_url` | `http://localhost:8000` | API base URL |
| `data_path` | `data/sample/checkins_sample.csv` | Check-in CSV path |

## 8. Database Design
The supplied Supabase schema contains:
- `users`: user identifiers.
- `venues`: venue metadata.
- `check_ins`: stored check-in events.
- `predictions`: prediction output, including the `topk` JSON value.
- `access_logs`: application event type and payload.

The database helper reads `SUPABASE_URL` and `SUPABASE_KEY` from environment variables or a local `.env` file. Credentials must never be hard-coded or committed. Database logging is best-effort.

## 9. Testing
Run the tests from the repository root:

```bash
pytest
```

The test suite covers data splitting and history retrieval, baseline and Markov prediction behavior, and API health/request validation. The team previously reported that the integrated main branch passed 9 tests. Run `pytest` again on the final synchronized branch to verify the current state.

## 10. Run Instructions
Start the API:

```bash
uvicorn src.api.main:app --port 8000
```

Start the Streamlit UI:

```bash
streamlit run ui/app.py
```

Run tests:

```bash
pytest
```

## 11. Key Notes
- Models are fitted using training data; evaluation follows chronological test events.
- The baseline is the fallback for unseen/short Markov states.
- The API caches prepared data and fitted models after initialization.
- `data_path` must point to a CSV with the six required check-in columns.
- Do not commit `.env`, Supabase credentials, or restricted full-dataset files.
- The reported accuracy values are from the evaluation results supplied by Member 3.

## 12. References
- Project repository: https://github.com/adithya5693a/predicting_users_next_location
- Dataset source: Foursquare NYC and Tokyo check-in dataset, Kaggle (as provided by the project team).
- FastAPI: https://fastapi.tiangolo.com/
- Streamlit: https://docs.streamlit.io/
- Pandas: https://pandas.pydata.org/docs/
- Pytest: https://docs.pytest.org/
