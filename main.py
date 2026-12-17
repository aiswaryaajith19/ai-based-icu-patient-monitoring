
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "logistic_regression_pipeline.joblib"
DATA_PATH = BASE_DIR / "prepared_dataset.csv"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")


# Load the final saved model
model = joblib.load(MODEL_PATH)

# Features in the exact training order
FEATURES = [
    "heartrate_mean",
    "heartrate_min",
    "heartrate_max",
    "heartrate_std",
    "heartrate_count",
    "sao2_mean",
    "sao2_min",
    "sao2_max",
    "sao2_std",
    "sao2_count",
    "respiration_mean",
    "respiration_min",
    "respiration_max",
    "respiration_std",
    "respiration_count",
]


# Prepare background data for SHAP
df = pd.read_csv(DATA_PATH)
X_background = df[FEATURES].copy()

imputer = model.named_steps["simpleimputer"]
scaler = model.named_steps["standardscaler"]
classifier = model.named_steps["logisticregression"]

background_imputed = imputer.transform(X_background)
background_scaled = scaler.transform(background_imputed)

# Create SHAP explainer for the final saved model
explainer = shap.LinearExplainer(
    classifier,
    background_scaled
)


# Input validation
class PatientInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heartrate_mean: float
    heartrate_min: float
    heartrate_max: float
    heartrate_std: float = Field(ge=0)
    heartrate_count: float = Field(ge=0)

    sao2_mean: float
    sao2_min: float
    sao2_max: float
    sao2_std: float = Field(ge=0)
    sao2_count: float = Field(ge=0)

    respiration_mean: float
    respiration_min: float
    respiration_max: float
    respiration_std: float = Field(ge=0)
    respiration_count: float = Field(ge=0)


app = FastAPI(
    title="AI-Based Patient Monitoring API",
    description=(
        "Experimental patient monitoring API with "
        "Logistic Regression and SHAP explanations."
    ),
    version="1.1.0",
)


@app.get("/")
def home():
    return {
        "message": "Patient Monitoring API is running",
        "status": "active"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "shap_loaded": True
    }


@app.post("/predict")
def predict(patient: PatientInput):

    # Convert input into a DataFrame with feature names
    input_data = patient.model_dump()
    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    values = input_df.to_numpy()

    if not np.isfinite(values).all():
        raise HTTPException(
            status_code=422,
            detail="All feature values must be finite numbers."
        )

    # Get prediction
    model_score = float(
        model.predict_proba(input_df)[0][1]
    )

    threshold = 0.5
    predicted_label = int(model_score >= threshold)

    # Transform input using the model's preprocessing
    input_imputed = imputer.transform(input_df)
    input_scaled = scaler.transform(input_imputed)

    # Calculate SHAP explanation
    shap_result = explainer(input_scaled)

    shap_values = shap_result.values[0]
    base_value = float(
        np.asarray(shap_result.base_values).reshape(-1)[0]
    )

    # Sort features by absolute SHAP contribution
    explanation = []

    for index, feature in enumerate(FEATURES):
        contribution = float(shap_values[index])

        explanation.append({
            "feature": feature,
            "input_value": float(input_df.iloc[0][feature]),
            "shap_value": round(contribution, 6),
            "direction": (
                "increases model output"
                if contribution > 0
                else "decreases model output"
                if contribution < 0
                else "no contribution"
            )
        })

    explanation.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True
    )

    if predicted_label == 1:
        interpretation = (
            "The model predicts an operational "
            "sustained abnormality pattern."
        )
    else:
        interpretation = (
            "The model does not predict an operational "
            "sustained abnormality pattern."
        )

    return {
        "model_score": round(model_score, 4),
        "predicted_label": predicted_label,
        "interpretation": interpretation,
        "threshold_used": threshold,
        "threshold_status": "Exploratory, not clinically validated",
        "shap_base_value": round(base_value, 6),
        "top_contributing_features": explanation[:5],
        "warning": (
            "Research prototype only. SHAP values describe "
            "model behaviour, not causation or clinical importance. "
            "This output is not a medical diagnosis or a "
            "clinically validated risk estimate."
        )
    }
