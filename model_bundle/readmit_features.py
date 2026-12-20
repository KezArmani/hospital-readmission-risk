"""Feature engineering for the hospital readmission model.

Used inside the saved sklearn Pipeline, so training and API inference apply
exactly the same transformation to raw encounter fields.
"""
import numpy as np
import pandas as pd

MED_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
            "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
            "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "insulin",
            "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
            "metformin-rosiglitazone", "metformin-pioglitazone"]

RAW_NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
               "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]

RAW_CATEGORICAL = ["age", "admission_type_id", "discharge_disposition_id",
                   "admission_source_id", "medical_specialty", "diag_1", "diag_2", "diag_3",
                   "max_glu_serum", "A1Cresult", "change", "diabetesMed"]

MODEL_INPUTS = RAW_NUMERIC + RAW_CATEGORICAL + MED_COLS

# Fields deliberately NOT used as model inputs (documented decisions)
EXCLUDED_FIELDS = {
    "patient_nbr": "grouping key only, never a feature",
    "readmitted": "target source (post-outcome)",
    "race": "sensitive attribute; kept for fairness checks only",
    "gender": "sensitive attribute; removed in v1.1 (adds < 0.001 ROC-AUC); fairness checks only",
    "weight": "96.9% missing",
    "payer_code": "39.6% missing, administrative, missingness drifts strongly with row order",
    "examide": "constant",
    "citoglipton": "constant",
}

# Discharge to expired (11, 19, 20, 21) or hospice (13, 14): readmission impossible or unlikely
EXCLUDED_DISCHARGE_IDS = [11, 13, 14, 19, 20, 21]

NUM_OUT = ["age_years", "time_in_hospital", "num_lab_procedures", "num_procedures",
           "num_medications", "number_outpatient", "number_emergency", "number_inpatient",
           "number_diagnoses", "total_prior_visits", "n_meds_changed", "n_meds_active"]
CAT_OUT = ["admission_type_id", "discharge_disposition_id", "admission_source_id",
           "medical_specialty", "diag_1_group", "diag_2_group", "diag_3_group",
           "max_glu_serum", "A1Cresult", "change", "diabetesMed"] + MED_COLS

# Final model (DS track decision, 17 Dec 2026): 4 inputs removed, chosen by grouped CV on the training folds
FINAL_DROPPED_RAW = ["max_glu_serum", "diabetesMed", "change"]
FINAL_DROPPED_ENGINEERED = ["n_meds_changed"]
FINAL_INPUTS = [c for c in MODEL_INPUTS if c not in FINAL_DROPPED_RAW]
FINAL_NUM_OUT = [c for c in NUM_OUT if c not in FINAL_DROPPED_ENGINEERED]
FINAL_CAT_OUT = [c for c in CAT_OUT if c not in FINAL_DROPPED_RAW]
# Neutral values used only when a field the model does not need is absent from the request
FILL_IF_ABSENT = {**{m: "No" for m in MED_COLS}, "max_glu_serum": "None", "A1Cresult": "None",
                  "change": "No", "diabetesMed": "No"}


def icd9_group(code):
    """Map an ICD-9 code to a broad group (Strack et al., 2014 grouping)."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "Missing"
    c = str(code).strip()
    if c in ("", "?", "nan"):
        return "Missing"
    if c[0] in ("V", "E"):
        return "Other"
    try:
        v = float(c)
    except ValueError:
        return "Other"
    if 390 <= v <= 459 or int(v) == 785:
        return "Circulatory"
    if 460 <= v <= 519 or int(v) == 786:
        return "Respiratory"
    if 520 <= v <= 579 or int(v) == 787:
        return "Digestive"
    if int(v) == 250:
        return "Diabetes"
    if 800 <= v <= 999:
        return "Injury"
    if 710 <= v <= 739:
        return "Musculoskeletal"
    if 580 <= v <= 629 or int(v) == 788:
        return "Genitourinary"
    if 140 <= v <= 239:
        return "Neoplasms"
    return "Other"


def age_to_years(a):
    """'[70-80)' -> 75.0 (band midpoint)."""
    try:
        lo, hi = str(a).strip("[)").split("-")
        return (float(lo) + float(hi)) / 2
    except Exception:
        return np.nan


def build_features(df):
    """Raw encounter fields -> model-ready feature frame."""
    df = df.assign(**{c: v for c, v in FILL_IF_ABSENT.items() if c not in df.columns})
    X = pd.DataFrame(index=df.index)
    X["age_years"] = df["age"].map(age_to_years)
    for c in RAW_NUMERIC:
        X[c] = pd.to_numeric(df[c], errors="coerce")
    X["total_prior_visits"] = X["number_outpatient"] + X["number_emergency"] + X["number_inpatient"]
    meds = df[MED_COLS].astype(str)
    X["n_meds_changed"] = meds.isin(["Up", "Down"]).sum(axis=1)
    X["n_meds_active"] = meds.isin(["Up", "Down", "Steady"]).sum(axis=1)
    for c in ["admission_type_id", "discharge_disposition_id", "admission_source_id",
              "max_glu_serum", "A1Cresult", "change", "diabetesMed"] + MED_COLS:
        X[c] = df[c].astype(str)
    X["medical_specialty"] = df["medical_specialty"].astype(str).replace({"?": "Missing", "nan": "Missing"})
    for i in (1, 2, 3):
        X[f"diag_{i}_group"] = df[f"diag_{i}"].map(icd9_group)
    return X[NUM_OUT + CAT_OUT]
