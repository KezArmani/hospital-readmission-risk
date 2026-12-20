"""Team readmission model (version 1.2.0): the model of Ogheneughwe Godwin AKISE, chosen on the shared training folds.

The feature step and the pipeline settings are his (hand-off `readmit_features.py`, joint review of the Data Science
track); this module packages them for the team with the changes agreed in the review:
    - gender is not an input (sensitive attribute, kept for the subgroup audit only);
    - the four inputs with no measurable value are removed: max_glu_serum, change, diabetesMed, n_meds_changed
      (37 inputs; his 41-input and 37-input versions tie on the shared folds, so the simpler one is kept);
    - the feature step is a transformer class of this module, so the saved pipeline loads with this file only;
    - an input check (`check_raw`) refuses missing fields, values not allowed and death or hospice discharges.
Model choice (shared training folds, rule fixed in advance): PR-AUC 0.231 against 0.220 for model 1.1, ahead on 5 of 5
folds; see readmission_team_final.ipynb, Part 2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

VERSION = "1.2.0"
MODEL_AUTHOR = "Ogheneughwe Godwin AKISE (model); KOUAME Koffi Fidèle (selection, threshold, package)"

# ============================================================================================
# @title 1. Raw fields of one discharge (names and codes of diabetic_data.csv)
# ============================================================================================
DRUGS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide", "glipizide",
         "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol", "troglitazone",
         "tolazamide", "insulin", "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
         "metformin-rosiglitazone", "metformin-pioglitazone"]            # 21 (examide, citoglipton: constant, unused)
RAW_NUMERIC = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
               "number_emergency", "number_inpatient", "number_diagnoses"]
RAW_CODES = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
RAW_FIELDS = RAW_NUMERIC + ["age"] + RAW_CODES + ["medical_specialty", "diag_1", "diag_2", "diag_3", "A1Cresult"] + DRUGS
AGE_BANDS = [f"[{a}-{a + 10})" for a in range(0, 100, 10)]
DRUG_VALUES = {"No", "Steady", "Up", "Down"}
A1C_VALUES = {"None", "Norm", ">7", ">8"}
EXCLUDED_DISCHARGE = {11, 13, 14, 19, 20, 21}                          # death or hospice: no score

# ============================================================================================
# @title 2. The model inputs built from the raw fields (his feature step, minus the agreed inputs)
# ============================================================================================
NUM_FEATURES = ["age_years", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
                "total_prior_visits", "n_meds_active"]
CAT_FEATURES = ["admission_type_id", "discharge_disposition_id", "admission_source_id", "medical_specialty",
                "diag_1_group", "diag_2_group", "diag_3_group", "A1Cresult"] + DRUGS
FEATURES = NUM_FEATURES + CAT_FEATURES
N_INPUTS = 37                                                          # his count: 41 inputs minus the four


def strack_group(code) -> str:
    """ICD-9-CM code -> diagnosis group of Strack et al. (2014), as in his feature step ('Other' outside every group)."""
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
    """'[70-80)' -> 75.0 (middle of the band)."""
    try:
        lo, hi = str(a).strip("[)").split("-")
        return (float(lo) + float(hi)) / 2
    except Exception:
        return np.nan


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw fields -> model inputs, row by row (his feature step, without the removed inputs)."""
    X = pd.DataFrame(index=raw.index)
    X["age_years"] = raw["age"].map(age_to_years)
    for c in RAW_NUMERIC:
        X[c] = pd.to_numeric(raw[c], errors="coerce")
    X["total_prior_visits"] = X["number_outpatient"] + X["number_emergency"] + X["number_inpatient"]
    meds = raw[DRUGS].astype(str)
    X["n_meds_active"] = meds.isin(["Up", "Down", "Steady"]).sum(axis=1)       # drugs given at discharge
    for c in RAW_CODES + ["A1Cresult"] + DRUGS:
        X[c] = raw[c].astype(str)
    X["medical_specialty"] = raw["medical_specialty"].astype(str).replace({"?": "Missing", "nan": "Missing"})
    for i in (1, 2, 3):
        X[f"diag_{i}_group"] = raw[f"diag_{i}"].map(strack_group)
    return X[FEATURES]


class TeamFeatures(BaseEstimator, TransformerMixin):
    """First step of the saved pipeline: raw fields in, model inputs out (nothing is learned here)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return build_features(pd.DataFrame(X))


def make_pipeline():
    """His pipeline settings: median imputation + scaling of the numbers, one-hot encoding with rare levels (< 50)
    grouped, XGBoost (400 trees, depth 5, learning rate 0.05, subsample and column sample 0.8, seed 42)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from xgboost import XGBClassifier
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False), CAT_FEATURES)])
    clf = XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                        tree_method="hist", eval_metric="logloss", enable_categorical=True, n_jobs=-1, random_state=42)
    return Pipeline([("features", TeamFeatures()), ("pre", pre), ("clf", clf)])


# ============================================================================================
# @title 3. Input check (before any score)
# ============================================================================================
def check_raw(raw: pd.DataFrame) -> list[str]:
    """Problems found in raw records (empty list when every record is valid)."""
    problems = [f"missing field: {c}" for c in RAW_FIELDS if c not in raw.columns]
    if problems:
        return problems
    r = raw.astype(str)
    for col, allowed in [("age", set(AGE_BANDS)), ("A1Cresult", A1C_VALUES)] + [(d, DRUG_VALUES) for d in DRUGS]:
        bad = ~r[col].isin(allowed)
        if bad.any():
            problems.append(f"{col}: value(s) not allowed {sorted(r.loc[bad, col].unique())[:5]}")
    for col in RAW_NUMERIC + RAW_CODES:
        if pd.to_numeric(r[col], errors="coerce").isna().any():
            problems.append(f"{col}: not a whole number")
    if not problems:
        excl = pd.to_numeric(r["discharge_disposition_id"]).isin(EXCLUDED_DISCHARGE)
        if excl.any():
            problems.append(f"discharge_disposition_id in {sorted(EXCLUDED_DISCHARGE)} (death or hospice): "
                            f"{int(excl.sum())} record(s) out of scope")
    return problems
