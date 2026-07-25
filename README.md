# Student Final Grade Prediction — Linear Regression Summative

## Mission & Problem
Our mission is to improve the quality of high-school education by changing the learning experience and student-teacher dynamics. This project predicts a student's **final grade (G3, 0-20)** from demographic, family, and study-habit factors, so schools can identify at-risk students early and redesign learning support around what actually drives outcomes.

**Dataset:** [Student Performance Data Set](https://archive.ics.uci.edu/dataset/320/student+performance) (Cortez & Silva, UCI Machine Learning Repository; also mirrored on Kaggle as "Student Alcohol Consumption" by `uciml`). We use the Portuguese-course subset (649 students, 33 features).

---

## GitHub Repository
https://github.com/MichaelAngelo-11/linear_regression_model

## Live API (Swagger UI)
**Public Swagger UI:** `https://YOUR-RENDER-APP.onrender.com/docs`
*(Replace with your deployed Render URL after deployment — see the "Deploy to Render" section below.)*


## Video Demo
**YouTube (≤7 min):** `https://youtu.be/YOUR-VIDEO-ID`

---

## Repository Structure
```
linear_regression_model/
├── summative/
│   ├── linear_regression/
│   │   ├── multivariate.ipynb      # EDA, feature engineering, 4-model comparison, best model saving
│   │   └── data/                   # student-por.csv, student-mat.csv
│   ├── API/
│   │   ├── main.py                 # FastAPI app (predict + retrain endpoints, CORS, Pydantic validation)
│   │   ├── prediction.py           # predict() function used by the API (Task 1 -> Task 2 bridge)
│   │   ├── model_utils.py          # Shared BGDModel class for the custom batch-gradient-descent model
│   │   ├── model/                  # Saved best_model.pkl, scaler.pkl, encoders, feature_columns.pkl
│   │   ├── requirements.txt        # Minimal deployment dependencies for Render
│   │   └── render.yaml             # Render deployment config
│   └── FlutterApp/                 # Single-page Flutter mobile app
├── generate_notebook.py            # Script that programmatically builds multivariate.ipynb
├── pyproject.toml                  # uv-managed project dependencies
├── uv.lock
└── README.md
```

---

## Task 1 — Model Training (Notebook)
Open `summative/linear_regression/multivariate.ipynb`. It:
1. Loads and explores the dataset (correlation heatmap + distribution plots, with interpretation).
2. Performs feature engineering: encodes categorical variables (Label + One-Hot Encoding), standardizes numeric features with `StandardScaler`.
3. Trains and compares **4 regression algorithms**:
   - Batch Gradient Descent Linear Regression (custom implementation)
   - Stochastic Gradient Descent Linear Regression (`SGDRegressor`)
   - Decision Tree Regressor
   - Random Forest Regressor (ensemble)
4. Plots loss curves (train vs test) for both gradient-descent models, and a before/after scatter plot with the fitted regression line.
5. Saves the best-performing model (by lowest test MSE) + all preprocessing artifacts to `summative/API/model/`.
6. Demonstrates a single-row prediction from the test set.

## Task 2 — API
`summative/API/main.py` (FastAPI):
- `GET /` — health check
- `POST /predict` — validated prediction endpoint (Pydantic `BaseModel` enforces data types + realistic range constraints on every input)
- `POST /retrain` — accepts a new labeled CSV upload and retrains/replaces the deployed model
- **CORS**: configured with a restricted `allow_origins` list (not `"*"`), `allow_methods=["GET","POST"]`, `allow_headers=["Content-Type","Authorization"]`, `allow_credentials=True`. Rationale: `/retrain` can mutate the live model, so an open wildcard origin would let any website trigger retraining or scrape predictions from a user's browser session — see comments in `main.py` for full reasoning.

### Run the API locally
```bash
cd linear_regression_model
uv sync
cd summative/API
uv run uvicorn main:app --reload
# Visit http://127.0.0.1:8000/docs
```

### Deploy to Render
1. Push this repo to GitHub.
2. On Render, create a new Web Service from `summative/API` as the root directory.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Once deployed, your Swagger UI is available at `https://<your-app>.onrender.com/docs`.

---

## Task 3 — Flutter Mobile App
Located in `summative/FlutterApp/`. A single-page app with:
- One text field per model input variable
- A **Predict** button
- A result/error display area

### Run the Flutter app
```bash
cd linear_regression_model/summative/FlutterApp
flutter pub get
```
Before running, open `lib/main.dart` and set `kApiBaseUrl` to your deployed Render URL:
```dart
const String kApiBaseUrl = "https://YOUR-RENDER-APP.onrender.com";
```
Then run on an emulator or physical device:
```bash
flutter run
```

---

## Package Management
This project uses **uv** for Python dependency and virtual environment management. Install dependencies with:
```bash
uv sync
```
A valid `pyproject.toml` and `uv.lock` are included at the repo root.
