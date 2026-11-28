Project Report: Predicting User's Next Location

1. Introduction

The project predicts a user's likely next venue from historical check-in records. It includes a popularity-based Baseline model and a Markov model that uses transitions between previously visited venues. A FastAPI service exposes predictions, while a Streamlit interface allows users to request and view ranked recommendations.

2. System Overview

The system consists of:

- Data loader: Reads and validates check-in CSV data, cleans fields, parses timestamps as UTC, and sorts records.
- Data split: Creates chronological per-user training and testing partitions to prevent future-data leakage.
- Recommendation models: Baseline popularity/history ranking and Markov transition-based prediction.
- Evaluation: Computes top-1 and top-5 recommendation accuracy.
- API: FastAPI endpoints for health checks and predictions.
- UI: Streamlit prediction page for submitting requests and viewing ranked recommendations.
- Database helpers: Optional Supabase logging and prediction persistence.

3. Dataset Description

The project uses only the cleaned Foursquare NYC check-in dataset. The Tokyo dataset is not used in this project.

Dataset property| Value
Total cleaned rows| 227,428
Number of users| 1,083
Number of venues| 38,333
Start date| 3 April 2012 (UTC)
End date| 16 February 2013 (UTC)
Training rows| 181,492
Testing rows| 45,936

A time-based split is performed separately for each user. Earlier check-ins are used for training and later check-ins are used for testing, preventing future-data leakage.

3.1 Data Contract

The check-in dataset uses these required columns:

Column| Type| Description
user_id| string| User identifier
venue_id| string| Visited venue identifier
category| string| Venue category
lat| float| Latitude
lon| float| Longitude
ts| UTC datetime| Check-in timestamp

The loader validates the required columns, trims identifier and category strings, converts coordinates to numeric values, parses timestamps as UTC, removes missing or invalid-coordinate rows, and sorts records by user and time.

4. Model Design

4.1 Baseline Model

The Baseline model ranks venues using a user's observed history and uses global venue popularity as a fallback. It provides a simple recommendation approach based on frequently visited venues.

4.2 Markov Model

The Markov model learns venue transition counts using the configured preceding-venue state. It uses previous venue visits to estimate the next likely venue.

When the state is unseen or insufficient, it falls back to the Baseline model and fills the requested recommendation list as needed.

4.3 Prediction Method

The model prediction interface is:

"predict_topk(history, k)"

It accepts a user's venue history and the requested number of recommendations. It returns a ranked list of predicted venue IDs. The method does not accept a user_id argument.

When a user has no available check-in history, the application uses a popular-venue fallback to generate recommendations.

5. Model Evaluation Results

The following evaluation results are supplied by Member 3 from "models/metrics.json" on the main branch.

Model| Top-1 Accuracy| Top-5 Accuracy
Baseline| 12.73%| 30.14%
Markov| 11.27%| 26.67%

5.1 Result Analysis

The Baseline model performs better than the Markov model on both top-1 and top-5 accuracy.

One possible explanation is that users frequently revisit their favourite places, making popularity and historical frequency useful signals. In comparison, Markov transitions are sparse across 38,333 venues, so many venue-to-venue transitions have limited observations. This can reduce the reliability of transition-based recommendations.

The Baseline model exceeds the Markov model by approximately 1.45 percentage points in top-1 accuracy and 3.47 percentage points in top-5 accuracy.

These results describe the supplied evaluation run and should not be generalized beyond the dataset and split used.

6. API and User Interface

- "GET /health" provides an API health check.
- "POST /predict" accepts "user_id", "model" (baseline or markov), and "k".
- The API validates the request and returns HTTP 400 for invalid request bodies.
- The API returns the user ID, selected model, ranked predictions, and latency.
- If a user has no check-in history, the application uses a popular-venue fallback.
- The Streamlit Predict page collects the inputs, calls the API, and displays ranked venue IDs and latency.
- The configured API URL is "http://localhost:8000".
- The UI uses the API rather than independently fitting models.

The API latency measured on the full dataset was approximately 1–6 milliseconds per request.

7. Configuration

Key| Value| Purpose
markov_order| 1| Number of preceding venues used for Markov state
history_len| 10| Recent history length
train_frac| 0.8| Chronological training fraction
seed| 42| Random seed
top_k| 5| Default recommendation count
api_url| http://localhost:8000| API base URL
data_path| data/sample/checkins_sample.csv| Check-in file loaded by the API

The "data_path" configuration key specifies the check-in CSV file used by the API. By default it points to the sample file in the repository. To use the full cleaned dataset, change data_path to its location. The full dataset is kept outside the GitHub repository and must not be committed.

8. Database Design

The supplied Supabase schema contains:

- users: User identifiers.
- venues: Venue metadata.
- check_ins: Stored check-in events.
- predictions: Prediction output, including the topk JSON value.
- access_logs: Application event type and payload.

The database helper reads "SUPABASE_URL" and "SUPABASE_KEY" from environment variables or a local ".env" file. Credentials must never be hard-coded or committed. Database logging is best-effort.

9. Testing

Run the tests from the repository root:

"pytest"

The test suite covers:

- Chronological data splitting and history retrieval.
- Baseline prediction behavior.
- Markov prediction behavior and Baseline fallback for unseen history.
- API health and request validation.

Integrated pytest result: Python 3.15.2, pytest 9.2.0, 13 passed, 1 warning in 0.31s. This result was supplied by the team lead.

10. Installed Library Versions

The following versions were verified in the project environment running Python 3.15.2:

Package| Installed version| Usage note
pandas| 3.1.1| Data loading and tabular data processing.
numpy| 2.5.5| Numerical operations.
scikit-learn| 1.9.1| Installed and listed as a dependency; not used by the Baseline or Markov recommendation models.
FastAPI| 0.165.0| HTTP API framework.
Uvicorn| 0.54.0| ASGI server used to run the API.
Streamlit| 1.67.0| Prediction user interface.
Supabase (supabase-py)| 2.34.1| Optional database logging and prediction persistence.
Requests| 2.34.2| HTTP requests.
PyYAML| 6.0.4| YAML configuration loading.
pytest| 9.2.0| Automated test framework.
httpx| 0.28.1| Required for API tests because FastAPI's TestClient uses it.

The dependency list is maintained in "requirements.txt". This file lists dependency names without pinned versions; the verified installed versions are recorded above.

11. Run Instructions

Start the API:

"uvicorn src.api.main:app --port 8000"

Start the Streamlit UI:

"streamlit run ui/app.py"

Run tests:

"pytest"

12. Key Notes

- Models are fitted using training data; evaluation follows chronological test events.
- The Baseline model is the fallback for unseen or insufficient Markov states.
- Users with no history receive popular-venue fallback recommendations.
- The model prediction method is "predict_topk(history, k)".
- The API loads and prepares data and fits the selected models during startup.
- Each prediction request retrieves user history, generates top-k predictions, logs the event, and saves the prediction.
- "data_path" must point to a CSV with the six required check-in columns.
- Only the cleaned Foursquare NYC check-in dataset is used. Tokyo is not used.
- The full cleaned Foursquare NYC dataset is kept outside the repository.
- Do not commit ".env", Supabase credentials, or restricted full-dataset files.
- The reported accuracy values are from "models/metrics.json", supplied by Member 3.

13. References

- Project repository: https://github.com/adithya5693a/predicting_users_next_location
- Dataset: Cleaned Foursquare NYC check-in dataset supplied by the project team.
- FastAPI: https://fastapi.tiangolo.com/
- Streamlit: https://docs.streamlit.io/
- Pandas: https://pandas.pydata.org/docs/
- NumPy: https://numpy.org/doc/
- scikit-learn: https://scikit-learn.org/stable/
- Uvicorn: https://www.uvicorn.org/
- Supabase Python client: https://supabase.com/docs/reference/python/introduction
- Requests: https://requests.readthedocs.io/
- PyYAML: https://pyyaml.org/wiki/PyYAMLDocumentation
- Pytest: https://docs.pytest.org/
- HTTPX: https://www.python-httpx.org/
