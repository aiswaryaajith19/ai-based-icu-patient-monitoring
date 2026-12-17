
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

DATA_FOLDER = Path(__file__).parent

DATASET_PATH = DATA_FOLDER / "prepared_dataset.csv"
MODEL_PATH = DATA_FOLDER / "logistic_regression_pipeline.joblib"


# --------------------------------------------------
# 2. LOAD DATA AND MODEL
# --------------------------------------------------

df = pd.read_csv(DATASET_PATH)

df = df.dropna(
    subset=["label", "uniquepid"]
).reset_index(drop=True)

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# 3. SELECT THE 15 MODEL FEATURES
# --------------------------------------------------

feature_columns = [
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

X = df[feature_columns]


# --------------------------------------------------
# 4. REMOVE CONSTANT FEATURES FOR LIME
# --------------------------------------------------

feature_variance = X.var()

lime_features = [
    column
    for column in feature_columns
    if feature_variance[column] > 0
]

constant_features = [
    column
    for column in feature_columns
    if feature_variance[column] == 0
]

if not lime_features:
    raise ValueError("No variable features available for LIME.")

print("Features used by the model:", len(feature_columns))
print("Variable features used by LIME:", len(lime_features))
print("Constant features excluded from LIME:", constant_features)


# --------------------------------------------------
# 5. SELECT THE PATIENT CASE
# --------------------------------------------------

patient_stay_id = 144815

patient_row = df[
    df["patientunitstayid"] == patient_stay_id
]

if patient_row.empty:
    raise ValueError(
        f"Patient stay {patient_stay_id} not found."
    )

patient_features = patient_row[
    feature_columns
].iloc[0]

actual_label = int(patient_row["label"].iloc[0])


# --------------------------------------------------
# 6. PREDICTION FUNCTION FOR LIME
# --------------------------------------------------

# LIME supplies only variable features.
# This function restores the complete 15-feature input.

constant_values = X[constant_features].iloc[0].to_dict()


def lime_predict(input_array):

    input_df = pd.DataFrame(
        input_array,
        columns=lime_features
    )

    for column in constant_features:
        input_df[column] = constant_values[column]

    input_df = input_df[feature_columns]

    return model.predict_proba(input_df)


# --------------------------------------------------
# 7. GET THE ORIGINAL MODEL PREDICTION
# --------------------------------------------------

patient_df = pd.DataFrame(
    [patient_features.to_dict()],
    columns=feature_columns
)

prediction_score = model.predict_proba(
    patient_df
)[0, 1]

predicted_label = int(prediction_score >= 0.5)


# --------------------------------------------------
# 8. CREATE LIME EXPLAINER
# --------------------------------------------------

explainer = LimeTabularExplainer(
    training_data=X[lime_features].to_numpy(dtype=float),
    feature_names=lime_features,
    class_names=[
        "No sustained abnormality",
        "Sustained abnormality"
    ],
    mode="classification",
    discretize_continuous=False,
    random_state=42,
)


# --------------------------------------------------
# 9. GENERATE EXPLANATION
# --------------------------------------------------

patient_lime_input = patient_features[
    lime_features
].to_numpy(dtype=float)

explanation = explainer.explain_instance(
    data_row=patient_lime_input,
    predict_fn=lime_predict,
    num_features=len(lime_features),
    num_samples=5000,
)


# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("LIME PATIENT EXPLANATION")
print("=" * 60)

print("Patient stay ID:", patient_stay_id)
print("Actual label:", actual_label)
print("Model score:", round(prediction_score, 4))
print("Predicted label:", predicted_label)

print("\nLIME explanation for sustained abnormality:")

for feature, weight in explanation.as_list(label=1):
    print(f"{feature}: {weight:.4f}")


# --------------------------------------------------
# 11. SAVE EXPLANATION
# --------------------------------------------------

explanation.save_to_file(
    str(DATA_FOLDER / "lime_patient_explanation.html")
)

fig = explanation.as_pyplot_figure(label=1)

fig.set_size_inches(10, 7)
fig.tight_layout()

fig.savefig(
    DATA_FOLDER / "lime_patient_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


print("\nExplanation saved:")
print("lime_patient_explanation.html")
print("lime_patient_explanation.png")

print("\nLIME explanation completed.")
