# Predicting User's Next Location — Project Report

## 1. Project overview
This project predicts likely next venues for a user from chronological venue check-ins. The shared data contract is `user_id`, `venue_id`, `category`, `lat`, `lon`, and UTC timestamp `ts`. The system provides a baseline popularity model and a first-order Markov transition model through a FastAPI service, with a Streamlit user interface and Supabase/PostgreSQL persistence.

## 2. Dataset
- **Dataset:** Foursquare NYC and Tokyo Check-in Dataset
- **Source:** [Kaggle — Foursquare NYC and Tokyo Check-in Dataset](https://www.kaggle.com/datasets/chetanism/foursquare-nyc-and-tokyo-checkin-dataset)
- **Project sample:** `data/sample/checkins_sample.csv`
- **Required columns:** `user_id` (string), `venue_id` (string), `category` (string), `lat` (float), `lon` (float), `ts` (UTC datetime).
- **Sample file check:** the team-provided sample was reported as 200 data rows and six columns. The loader validates required columns, normalizes timestamps to UTC, drops incomplete/invalid rows, checks coordinate bounds, and sorts by user and time.

## 3. System components
- **Data loading and preparation:** `src/data/loader.py`
- **Models:** `src/models/` (`baseline`, `markov`)
- **API:** `src/api/main.py` (`app`)
- **User interface:** `ui/app.py` (Streamlit)
- **Database integration:** `src/db/supabase_client.py`
- **Database schema:** `db/schema.sql`
- **Configuration:** `config.yaml`
- **Member 5 tests:** `tests/test_data.py`, `tests/test_models.py`, `tests/test_api.py`

## 4. Libraries and versions
The following versions were supplied by M1 for the project report. They are recorded as team-provided version information and have not been independently installed or reproduced in this document-generation environment.

| Library | Version |
|---|---:|
| pandas | 3.1.1 |
| numpy | 2.5.5 |
| scikit-learn | 1.9.1 |
| fastapi | 0.165.0 |
| uvicorn | 0.54.0 |
| streamlit | 1.67.0 |
| supabase | 2.34.1 |
| requests | 2.34.2 |
| pyyaml | 6.0.4 |
| pytest | 9.2.0 |
| httpx | 0.28.1 |

**Python:** M1 reported Python 3.15. The shared contract requires Python 3.10 or newer. Confirm the final runtime version used by the team before submission.

## 5. Configuration
The agreed `config.yaml` contract is:
```yaml
markov_order: 1
history_len: 10
train_frac: 0.8
seed: 42
top_k: 5
api_url: http://localhost:8000
```
The API request accepts `user_id`, `model` (`baseline` or `markov`, default `baseline`) and `k` (1–10, default 5).

## 6. Database
The supplied `db/schema.sql` defines five tables:
- `users(user_id)`
- `venues(venue_id, category, lat, lon)`
- `check_ins(id, user_id, venue_id, ts)`
- `predictions(id, user_id, model, topk, created_at)`
- `access_logs(id, event_type, payload, created_at)`

The SQL file defines primary keys on `users.user_id`, `venues.venue_id`, and each table's `id` identity column. The supplied SQL does not declare foreign-key constraints, secondary indexes, or row-level security policies. Table access permissions therefore need to be confirmed from the live Supabase project; this report does not assume or invent them.

## 7. Testing
Member 5 tests cover:
- chronological split: no user's training records occur later than that user's test records;
- user history: returns no more than the requested number of latest venue IDs;
- baseline model: returns up to `k` venue IDs without duplicates;
- Markov model: unseen state falls back to the baseline ranking;
- API validation: empty/whitespace `user_id` and `k=0` return HTTP 400.

Run from the repository root:
```bash
pytest -q tests/test_data.py tests/test_models.py tests/test_api.py
```
The API validation tests deliberately send invalid requests that are rejected before the API attempts to load the sample dataset.

## 8. Repository
- **Repository:** https://github.com/adithya5693a/predicting_users_next_location
- **Data branch reference:** https://github.com/adithya5693a/predicting_users_next_location/tree/m2-data
- **Database schema:** https://github.com/adithya5693a/predicting_users_next_location/blob/m4-ui-db/db/schema.sql

## 9. References
1. Chetanism, *Foursquare NYC and Tokyo Check-in Dataset*, Kaggle. https://www.kaggle.com/datasets/chetanism/foursquare-nyc-and-tokyo-checkin-dataset
2. Project repository. https://github.com/adithya5693a/predicting_users_next_location
3. FastAPI documentation. https://fastapi.tiangolo.com/
4. Streamlit documentation. https://docs.streamlit.io/
5. Supabase documentation. https://supabase.com/docs
6. pandas documentation. https://pandas.pydata.org/docs/
7. scikit-learn documentation. https://scikit-learn.org/stable/
