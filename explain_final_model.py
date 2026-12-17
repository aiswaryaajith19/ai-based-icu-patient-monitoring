
from pathlib import Path

import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt


# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Load the final saved model
model_path = BASE_DIR / "logistic_regression_pipeline.joblib"
model = joblib.load(model_path)

# Load prepared dataset
data_path = BASE_DIR / "prepared_dataset.csv"
df = pd.read_csv(data_path)

# Features used during model training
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

# Select the same patient stay used in our LIME test
patient_stay_id = 144815

patient_row = df.loc[
    df["patientunitstayid"] == patient_stay_id
]

if patient_row.empty:
    raise ValueError(
        f"Patient stay {patient_stay_id} not found."
    )

X = df[FEATURES].copy()
patient = patient_row[FEATURES].copy()

# Get prediction from the final saved model
score = float(model.predict_proba(patient)[0][1])

actual_label = int(patient_row["label"].iloc[0])

print("Patient stay ID:", patient_stay_id)
print("Actual label:", actual_label)
print("Final model score:", round(score, 4))
print("Predicted label:", int(score >= 0.5))

# Transform data through the preprocessing steps
imputer = model.named_steps["simpleimputer"]
scaler = model.named_steps["standardscaler"]
classifier = model.named_steps["logisticregression"]

X_imputed = imputer.transform(X)
X_scaled = scaler.transform(X_imputed)

patient_imputed = imputer.transform(patient)
patient_scaled = scaler.transform(patient_imputed)

# SHAP explanation for the final Logistic Regression model
explainer = shap.LinearExplainer(
    classifier,
    X_scaled
)

shap_values = explainer(patient_scaled)

# Global feature importance
mean_importance = abs(
    explainer(X_scaled).values
).mean(axis=0)

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "mean_absolute_shap": mean_importance
})

importance_df = importance_df.sort_values(
    "mean_absolute_shap",
    ascending=False
)

print("\nGlobal SHAP feature importance:")
print(importance_df.to_string(index=False))

# Save global importance plot
plt.figure()
shap.plots.bar(
    explainer(X_scaled),
    max_display=15,
    show=False
)
plt.tight_layout()
plt.savefig(
    BASE_DIR / "final_model_shap_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# Save individual patient explanation
plt.figure()
shap.plots.waterfall(
    shap_values[0],
    max_display=15,
    show=False
)
plt.tight_layout()
plt.savefig(
    BASE_DIR / "final_model_shap_patient.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nSHAP explanations saved successfully.")
print("1. final_model_shap_importance.png")
print("2. final_model_shap_patient.png")
