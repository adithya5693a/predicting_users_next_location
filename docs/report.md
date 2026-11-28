Project Report — Predicting User's Next Location
Project overview
This project predicts a user's next likely venue from historical check-in records. It includes CSV data preparation, baseline and Markov prediction models, a FastAPI prediction service, a Streamlit UI, and optional Supabase logging/persistence.
Implemented components
src/data/loader.py: loads and validates the six-column check-in contract, parses timestamps as UTC, performs chronological per-user splitting, and retrieves user histories.
src/models/: provides baseline and Markov predictors, a model factory, and top-k evaluation.
src/api/main.py: exposes GET /health and POST /predict, initializes/caches fitted models, validates requests, and attempts event/prediction logging.
src/db/supabase_client.py: provides best-effort log_event and save_prediction helpers.
db/schema.sql: defines users, venues, check_ins, predictions, and access_logs.
ui/app.py: Streamlit interface for user ID, model, k, API invocation, and ranked results.
Configuration
The root config.yaml contains:
markov_order: 1
history_len: 10
train_frac: 0.8
seed: 42
top_k: 5
api_url: http://localhost:8000
data_path: data/sample/checkins_sample.csv
Running the application
From the repository root:
uvicorn src.api.main:app --port 8000
In another terminal:
streamlit run ui/app.py
Run tests from the repository root:
pytest
Dataset reference
Foursquare NYC and Tokyo check-in dataset: https://www.kaggle.com/datasets/chetanism/foursquare-nyc-and-tokyo-checkin-dataset
Libraries and frameworks
The project contract allows these dependencies: pandas, numpy, scikit-learn, fastapi, uvicorn, streamlit, supabase, requests, pyyaml, pytest. Exact installed versions should be taken from the repository's final dependency file/environment rather than assumed in this report.
Database
The Supabase SQL schema creates five tables: users, venues, check_ins, predictions, and access_logs. predictions.topk and access_logs.payload are JSONB fields. The supplied schema does not declare foreign-key constraints or row-level security/access policies.
Repository
https://github.com/adithya5693a/predicting_users_next_location
Notes
The Streamlit UI has fake-response support, but USE_FAKE_RESPONSE is false by default. Its ui_opened logging placeholder is currently not implemented. Supabase writes are best-effort and should not prevent API predictions from being returned.
