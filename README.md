# Student Final Grade Prediction

## The Problem
High schools often only find out a student is struggling once it's too late to help. This project uses a linear regression model to predict a student's final grade (G3, on a 0-20 scale) based on demographic info, family background, and study habits, so schools can spot at-risk students earlier and focus support where it's actually needed.

**Dataset:** [Student Performance Data Set](https://archive.ics.uci.edu/dataset/320/student+performance) (Cortez & Silva, UCI Machine Learning Repository, also mirrored on Kaggle as "Student Alcohol Consumption" by `uciml`). Using the Portuguese-course subset - 649 students, 33 features.

---

## Links
- **GitHub Repo:** https://github.com/MichaelAngelo-11/linear_regression_model
- **Live API (Swagger UI):** https://student-grade-prediction-api-icsr.onrender.com/docs
- **Video Demo:** https://youtu.be/Vd8OIX8oeXE

---

## Project Structure
```
linear_regression_model/
├── summative/
│   ├── linear_regression/
│   │   ├── multivariate.ipynb      # EDA, feature engineering, model comparison, saves the best model
│   │   └── data/                   # student-por.csv, student-mat.csv
│   ├── API/
│   │   ├── main.py                 # FastAPI app - predict + retrain endpoints, CORS, validation
│   │   ├── prediction.py           # predict() function used by the API
│   │   ├── model_utils.py          # BGDModel class for the custom gradient descent model
│   │   ├── model/                  # Saved best_model.pkl, scaler, encoders, feature columns
│   │   ├── requirements.txt        # Deployment dependencies for Render
│   │   └── render.yaml             # Render deployment config
│   └── FlutterApp/                 # Single-page Flutter mobile app
├── generate_notebook.py            # Script that builds multivariate.ipynb
├── pyproject.toml                  # uv-managed project dependencies
├── uv.lock
└── README.md
```

---

## The Notebook
Open `summative/linear_regression/multivariate.ipynb`. It walks through:
1. Loading and exploring the dataset - correlation heatmap, distribution plots, with some interpretation along the way.
2. Feature engineering: encoding categorical variables (label + one-hot), standardizing numeric features with `StandardScaler`.
3. Training and comparing 4 regression models:
   - Batch Gradient Descent Linear Regression (built from scratch)
   - Stochastic Gradient Descent Linear Regression (`SGDRegressor`)
   - Decision Tree Regressor
   - Random Forest Regressor
4. Loss curves (train vs test) for both gradient descent models, plus a before/after scatter plot with the fitted line.
5. Saving whichever model performed best (lowest test MSE) along with the preprocessing artifacts to `summative/API/model/`.
6. A quick single-row prediction from the test set to sanity-check everything.

## The API
`summative/API/main.py`, built with FastAPI:
- `GET /` - health check
- `POST /predict` - validated prediction endpoint. Pydantic enforces data types and realistic ranges on every input.
- `POST /retrain` - upload a new labeled CSV and it retrains/replaces the deployed model.
- **CORS** is locked down to a specific `allow_origins` list instead of `"*"`, with `allow_methods=["GET","POST"]`, `allow_headers=["Content-Type","Authorization"]`, and `allow_credentials=True`. Since `/retrain` can change the live model, an open wildcard origin would let any random website trigger a retrain or scrape predictions through a user's browser session - see the comments in `main.py` for the full reasoning.

### Running the API locally
```bash
cd linear_regression_model
uv sync
cd summative/API
uv run uvicorn main:app --reload
# Visit http://127.0.0.1:8000/docs
```

### Deploying to Render
1. Push this repo to GitHub.
2. On Render, create a new Web Service with `summative/API` as the root directory.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Once it's deployed, the Swagger UI lives at `https://<your-app>.onrender.com/docs`.

---

## The Mobile App
Located in `summative/FlutterApp/`. A single-page Flutter app with:
- One text field per model input
- A Predict button
- A results/error area

### Running it
```bash
cd linear_regression_model/summative/FlutterApp
flutter pub get
```
Before running, open `lib/main.dart` and point `kApiBaseUrl` at your deployed Render URL:
```dart
const String kApiBaseUrl = "https://YOUR-RENDER-APP.onrender.com";
```
Then run it on an emulator or physical device:
```bash
flutter run
```

---

## Package Management
This project uses **uv** for Python dependencies and virtual environments. Install everything with:
```bash
uv sync
```
`pyproject.toml` and `uv.lock` are both at the repo root.
