# AMDOR Analytics API contract: Data Science -> AI Engineering (v1.2-final, team model)

**AMDOR Analytics** · Hospital Readmission Risk Prediction · model `readmission-ds-v1.2-final`
Contract drafted by **Ogheneughwe Godwin AKISE** (draft v1.0) and adopted by the Data Science track in the joint review.
Model: his pipeline (37 inputs), chosen on the shared training folds; final fit and threshold record by Godwin; independent
rebuild, package and automated checks by KOUAME Koffi Fidèle. Files: `model_config.json`, `input_schema.json`, `sample_request.json`,
`sample_response.json`, `predict.py`, `requirements-model.txt`.

## How AI Engineering uses it
```python
import sys; sys.path.insert(0, "path/to/DS_handoff_v1.2_final")
from predict import predict          # loads the pipeline and the config once
result = predict(request_dict)       # returns the response below
```
A FastAPI route passes the JSON body to `predict()` and returns 200 when `ok` is true, 422 with `errors` when it is false.

## Request
* **Required (13):** `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`, `age`, `admission_type_id`, `discharge_disposition_id`, `admission_source_id`, `diag_1`
* **Optional, with defaults (25):** the 21 medication fields (default `"No"`), `A1Cresult` (default `"None"`,
  not tested), `medical_specialty`, `diag_2`, `diag_3` (default `"?"`, unknown)
* **Accepted but not used:** `gender`, `max_glu_serum`, `change`, `diabetesMed`, `examide`, `citoglipton` (requests
  written for v1.0 keep working)
* **Allowed values and numeric ranges** are in `input_schema.json` and `model_config.json`. IDs are integers from the supported training codes. Numeric limits and category lists are in the bundled schema. `age` is a band such as `"[70-80)"`.
* **Never send** `patient_nbr`, names, race or any identifier. `gender` is not used by the model.

## Response
```json
{
  "ok": true,
  "probability_readmit_30d": 0.1044,
  "predicted_class": 0,
  "threshold": 0.16,
  "message": "Estimated risk is below the follow-up threshold.",
  "model_version": "readmission-ds-v1.2-final",
  "risk_percent": 10.4,
  "threshold_percent": 16.0,
  "display": {
    "headline": "Estimated 30-day readmission risk: 10.4%",
    "decision": "Below the follow-up threshold (16%).",
    "reference": "Average for all discharges: 11.4%."
  },
  "display_text": "Estimated 30-day readmission risk: 10.4%. Below the follow-up threshold (16%). Average for all discharges: 11.4%.",
  "disclaimer": "Learning prototype only. This estimate describes statistical associations in historical data and is not a diagnosis, treatment recommendation or clinical instruction."
}
```
Display additions from the 19 December 2026 Data Science handoff are additive. The reference comes from `reference_rate` in `model_config.json` and describes the training cohort. If a below-threshold risk would round up to the displayed threshold, it is rounded down to one decimal. For the D2 fixture, this produces 15.9% with a 16% threshold.

Each excluded discharge code (11, 13, 14, 19, 20 or 21) produces a single expired/hospice scope error.

Error example: `{"ok": false, "errors": ["number_inpatient must be a number", "discharge_disposition_id is expired/hospice; out of scope for this model"]}`

## Changes from draft v1.0
| Item | Draft v1.0 | v1.2 (team model) |
|---|---|---|
| Model | XGBoost depth 5, 42 raw inputs | same model, 38 raw fields -> 37 inputs (gender and four inputs removed) |
| Required fields | 15 (with `gender`, `diabetesMed`) | 13 (`gender`, `diabetesMed` accepted, not used) |
| Threshold | 0.16 (5:1 cost rule) | 0.16 (minimum cost at 5:1 on validation, recorded before the test) |
| Library set | xgboost 3.4.1, pandas 3.0.5, numpy 2.5.3 (need Python 3.12 or later) | `requirements-model.txt` (Python 3.11) |

## Display rules for the app (from the draft, unchanged)
* Render the one-decimal headline, decision line and optional reference from `display`. Show the disclaimer next to the result.
* Describe the result as "estimated risk", never as "will be readmitted".
* Factors shown to users must come only from the model's global importance (prior inpatient stays, discharge
  destination, diagnosis group). Do not invent medical explanations.
* Read the threshold from the response; never hard-code it.

## Integration tests (T1 to T7)
`python run_integration_tests.py` runs them: T1 happy path, T2 missing required field, T3 out of scope, T4 wrong type,
T5 required fields only, T6 threshold read from the config, T7 disclaimer returned.
