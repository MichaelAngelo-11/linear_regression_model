"""
main.py — FastAPI application exposing the Student Final Grade (G3) prediction
model built in summative/linear_regression/multivariate.ipynb.

Endpoints:
    GET  /                 -> health check / welcome message
    POST /predict          -> returns a predicted final grade (G3) given
                               validated student feature inputs
    POST /retrain          -> accepts a CSV upload of new labeled student
                               records and retrains the model, replacing the
                               currently deployed best model
"""
from __future__ import annotations

import os
import io
from typing import Literal

import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from prediction import predict as run_prediction, _MODEL_DIR, BINARY_COLS, MULTI_CAT_COLS
from model_utils import BGDModel

app = FastAPI(
    title="Student Final Grade Prediction API",
    description=(
        "Predicts a high-school student's final grade (G3, 0-20) from "
        "demographic, family, and study-habit features, in support of a "
        "mission to improve the quality of education through data-driven "
        "insight into student learning experience."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS Configuration
# ---------------------------------------------------------------------------
# Reasoning:
#   - allow_origins is restricted to the specific origins that legitimately
#     need to call this API (the Flutter web/dev origins + a placeholder for
#     the deployed Flutter web build, if any). We deliberately AVOID "*"
#     because this endpoint accepts a POST /retrain that can mutate the
#     deployed model — an open wildcard would let ANY website silently
#     trigger retraining or scrape prediction results from a user's browser
#     session. During local development we also allow localhost origins used
#     by `flutter run -d chrome` and `flutter run -d web-server`.
#   - allow_methods is restricted to only GET and POST, since this API does
#     not need PUT/PATCH/DELETE.
#   - allow_headers is restricted to the headers our client actually sends
#     (Content-Type for JSON bodies, Authorization reserved for future auth).
#   - allow_credentials is True to support cookie/auth-header based requests
#     from the allowed origins, consistent with allow_origins NOT being "*"
#     (browsers reject credentialed requests combined with a wildcard origin
#     anyway).
ALLOWED_ORIGINS = [
    "http://localhost",
    "http://localhost:8080",
    "http://127.0.0.1",
    "http://127.0.0.1:8080",
    "http://localhost:5000",
    # TODO: replace with your deployed Flutter web app's real origin, e.g.
    # "https://your-flutter-app.web.app"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


# ---------------------------------------------------------------------------
# Pydantic Schema — Data types + Range Constraints
# ---------------------------------------------------------------------------
class StudentFeatures(BaseModel):
    school: Literal["GP", "MS"] = Field(..., description="Student's school")
    sex: Literal["F", "M"] = Field(..., description="Student's sex")
    age: int = Field(..., ge=15, le=22, description="Student's age (15-22)")
    address: Literal["U", "R"] = Field(..., description="Home address type: Urban/Rural")
    famsize: Literal["LE3", "GT3"] = Field(..., description="Family size: <=3 or >3")
    Pstatus: Literal["T", "A"] = Field(..., description="Parent's cohabitation status: Together/Apart")
    Medu: int = Field(..., ge=0, le=4, description="Mother's education level (0-4)")
    Fedu: int = Field(..., ge=0, le=4, description="Father's education level (0-4)")
    Mjob: Literal["teacher", "health", "services", "at_home", "other"] = Field(..., description="Mother's job")
    Fjob: Literal["teacher", "health", "services", "at_home", "other"] = Field(..., description="Father's job")
    reason: Literal["home", "reputation", "course", "other"] = Field(..., description="Reason for choosing school")
    guardian: Literal["mother", "father", "other"] = Field(..., description="Student's guardian")
    traveltime: int = Field(..., ge=1, le=4, description="Home to school travel time (1-4)")
    studytime: int = Field(..., ge=1, le=4, description="Weekly study time (1-4)")
    failures: int = Field(..., ge=0, le=4, description="Number of past class failures (0-4)")
    schoolsup: Literal["yes", "no"] = Field(..., description="Extra educational support")
    famsup: Literal["yes", "no"] = Field(..., description="Family educational support")
    paid: Literal["yes", "no"] = Field(..., description="Extra paid classes")
    activities: Literal["yes", "no"] = Field(..., description="Extra-curricular activities")
    nursery: Literal["yes", "no"] = Field(..., description="Attended nursery school")
    higher: Literal["yes", "no"] = Field(..., description="Wants to take higher education")
    internet: Literal["yes", "no"] = Field(..., description="Internet access at home")
    romantic: Literal["yes", "no"] = Field(..., description="In a romantic relationship")
    famrel: int = Field(..., ge=1, le=5, description="Quality of family relationships (1-5)")
    freetime: int = Field(..., ge=1, le=5, description="Free time after school (1-5)")
    goout: int = Field(..., ge=1, le=5, description="Going out with friends (1-5)")
    Dalc: int = Field(..., ge=1, le=5, description="Workday alcohol consumption (1-5)")
    Walc: int = Field(..., ge=1, le=5, description="Weekend alcohol consumption (1-5)")
    health: int = Field(..., ge=1, le=5, description="Current health status (1-5)")
    absences: int = Field(..., ge=0, le=93, description="Number of school absences (0-93)")
    G1: int = Field(..., ge=0, le=20, description="First period grade (0-20)")
    G2: int = Field(..., ge=0, le=20, description="Second period grade (0-20)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "school": "GP", "sex": "F", "age": 17, "address": "U",
                "famsize": "GT3", "Pstatus": "T", "Medu": 4, "Fedu": 4,
                "Mjob": "teacher", "Fjob": "other", "reason": "course",
                "guardian": "mother", "traveltime": 1, "studytime": 3,
                "failures": 0, "schoolsup": "no", "famsup": "yes",
                "paid": "no", "activities": "yes", "nursery": "yes",
                "higher": "yes", "internet": "yes", "romantic": "no",
                "famrel": 4, "freetime": 3, "goout": 2, "Dalc": 1,
                "Walc": 1, "health": 5, "absences": 2, "G1": 14, "G2": 15,
            }
        }
    }


class PredictionResponse(BaseModel):
    predicted_G3: float
    message: str = "Prediction successful"


class RetrainResponse(BaseModel):
    message: str
    n_rows_used: int
    new_test_mse: float
    new_test_r2: float


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
def read_root():
    return {
        "message": "Student Final Grade Prediction API is running.",
        "docs": "/docs",
        "mission": "Improving education quality via data-driven insight into student learning experience.",
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_grade(features: StudentFeatures):
    try:
        prediction = run_prediction(features.model_dump())
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=422, detail=f"Prediction failed: {exc}")
    return PredictionResponse(predicted_G3=prediction)


@app.post("/retrain", response_model=RetrainResponse, tags=["Retraining"])
async def retrain_model(file: UploadFile = File(...)):
    """
    Trigger retraining of the deployed model using newly uploaded labeled
    data (a CSV in the same schema as the original dataset, semicolon or
    comma separated, must include a G3 target column).

    This retrains a fresh Random Forest Regressor (the same family as our
    best-performing model class) on the uploaded data, re-fits the scaler,
    and overwrites the model artifacts used by /predict.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")

    contents = await file.read()
    try:
        try:
            df = pd.read_csv(io.BytesIO(contents), sep=";")
            if df.shape[1] == 1:
                raise ValueError("wrong separator")
        except Exception:
            df = pd.read_csv(io.BytesIO(contents), sep=",")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    if "G3" not in df.columns:
        raise HTTPException(status_code=400, detail="Uploaded CSV must contain a 'G3' target column")

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, r2_score

    df_enc = df.copy()
    new_label_encoders = {}
    for col in BINARY_COLS:
        if col not in df_enc.columns:
            raise HTTPException(status_code=400, detail=f"Missing required column: {col}")
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col].astype(str))
        new_label_encoders[col] = le

    df_enc = pd.get_dummies(df_enc, columns=[c for c in MULTI_CAT_COLS if c in df_enc.columns], drop_first=True)
    bool_cols = df_enc.select_dtypes(include=["bool"]).columns
    df_enc[bool_cols] = df_enc[bool_cols].astype(int)

    if "G3" not in df_enc.columns:
        raise HTTPException(status_code=400, detail="G3 column lost during preprocessing")

    X = df_enc.drop(columns=["G3"])
    y = df_enc["G3"]
    new_feature_columns = X.columns.tolist()

    if len(df_enc) < 10:
        raise HTTPException(status_code=400, detail="Need at least 10 rows of data to retrain")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    new_scaler = StandardScaler()
    X_train_scaled = new_scaler.fit_transform(X_train)
    X_test_scaled = new_scaler.transform(X_test)

    new_model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    new_model.fit(X_train_scaled, y_train)

    test_pred = new_model.predict(X_test_scaled)
    test_mse = float(mean_squared_error(y_test, test_pred))
    test_r2 = float(r2_score(y_test, test_pred))

    # Persist new artifacts, replacing the deployed model
    joblib.dump(new_model, os.path.join(_MODEL_DIR, "best_model.pkl"))
    joblib.dump(new_scaler, os.path.join(_MODEL_DIR, "scaler.pkl"))
    joblib.dump(new_label_encoders, os.path.join(_MODEL_DIR, "label_encoders.pkl"))
    joblib.dump(new_feature_columns, os.path.join(_MODEL_DIR, "feature_columns.pkl"))

    # Reload the prediction module's cached globals so subsequent /predict
    # calls use the freshly retrained model without needing a server restart.
    import prediction as prediction_module
    prediction_module._model = new_model
    prediction_module._scaler = new_scaler
    prediction_module._label_encoders = new_label_encoders
    prediction_module._feature_columns = new_feature_columns

    return RetrainResponse(
        message="Model retrained successfully using uploaded data.",
        n_rows_used=len(df_enc),
        new_test_mse=round(test_mse, 4),
        new_test_r2=round(test_r2, 4),
    )
