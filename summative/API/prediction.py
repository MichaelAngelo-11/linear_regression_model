"""
prediction.py

Loads the best-performing model (selected in the training notebook,
summative/linear_regression/multivariate.ipynb) along with its preprocessing
artifacts (StandardScaler, LabelEncoders, feature column order) and exposes
a single `predict(features: dict) -> float` function.

This function is the bridge between Task 1 (model training) and Task 2
(FastAPI). It applies EXACTLY the same preprocessing pipeline used during
training:
  1. Label-encode binary categorical columns
  2. One-hot encode multi-category nominal columns
  3. Reindex to the exact feature column order used at training time
  4. Standardize using the fitted StandardScaler
  5. Predict using the saved best model
"""
from __future__ import annotations

import os
import pandas as pd
import joblib

# Ensure model_utils.BGDModel is importable so joblib can unpickle it
# regardless of which directory this module is imported from.
from model_utils import BGDModel  # noqa: F401  (needed for unpickling)

_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

_model = joblib.load(os.path.join(_MODEL_DIR, "best_model.pkl"))
_scaler = joblib.load(os.path.join(_MODEL_DIR, "scaler.pkl"))
_label_encoders = joblib.load(os.path.join(_MODEL_DIR, "label_encoders.pkl"))
_feature_columns = joblib.load(os.path.join(_MODEL_DIR, "feature_columns.pkl"))
_multi_cat_cols = joblib.load(os.path.join(_MODEL_DIR, "multi_cat_cols.pkl"))

BINARY_COLS = list(_label_encoders.keys())
MULTI_CAT_COLS = list(_multi_cat_cols)


def _preprocess(features: dict) -> pd.DataFrame:
    """Convert a raw feature dict into the exact numeric, scaled row the
    model expects."""
    df = pd.DataFrame([features])

    # 1. Label encode binary columns
    for col in BINARY_COLS:
        le = _label_encoders[col]
        df[col] = le.transform(df[col].astype(str))

    # 2. One-hot encode multi-category columns
    df = pd.get_dummies(df, columns=MULTI_CAT_COLS, drop_first=True)

    # 3. Reindex to match training feature columns exactly (fills any
    #    missing dummy columns with 0, drops anything unexpected)
    df = df.reindex(columns=_feature_columns, fill_value=0)

    # 4. Scale
    scaled = _scaler.transform(df)
    return scaled


def predict(features: dict) -> float:
    """
    Make a single prediction of a student's final grade (G3) given raw
    (unencoded, unscaled) input feature values.

    Parameters
    ----------
    features : dict
        Dictionary containing all raw input fields expected by the model
        (see summative/API/main.py's Pydantic schema for the full list).

    Returns
    -------
    float
        Predicted final grade (G3), typically in the range 0-20.
    """
    X_scaled = _preprocess(features)
    prediction = _model.predict(X_scaled)[0]
    # Clip to realistic grade bounds
    prediction = max(0.0, min(20.0, float(prediction)))
    return round(prediction, 2)


if __name__ == "__main__":
    # Quick manual smoke test using a plausible sample student record
    sample = {
        "school": "GP",
        "sex": "F",
        "age": 17,
        "address": "U",
        "famsize": "GT3",
        "Pstatus": "T",
        "Medu": 4,
        "Fedu": 4,
        "Mjob": "teacher",
        "Fjob": "other",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 1,
        "studytime": 3,
        "failures": 0,
        "schoolsup": "no",
        "famsup": "yes",
        "paid": "no",
        "activities": "yes",
        "nursery": "yes",
        "higher": "yes",
        "internet": "yes",
        "romantic": "no",
        "famrel": 4,
        "freetime": 3,
        "goout": 2,
        "Dalc": 1,
        "Walc": 1,
        "health": 5,
        "absences": 2,
        "G1": 14,
        "G2": 15,
    }
    result = predict(sample)
    print(f"Predicted final grade (G3): {result}")
