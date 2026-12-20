# Hospital Readmission Risk Prediction — final Data Science integration

The local Streamlit and FastAPI prototype serves the team model `readmission-ds-v1.2-final`. The Data Science team supplied the fitted XGBoost pipeline, preprocessing, contract, and test fixtures. The AI Engineering layer supplies the form, HTTP routes, version logging, and integration checks. Use synthetic encounters in the app.

## Run on Windows

Extract this release into its own folder. Open PowerShell in the folder containing this README. Stop earlier FastAPI and Streamlit sessions before reusing their ports.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\model_bundle\verify_handoff.py
.\.venv\Scripts\python.exe .\model_bundle\run_integration_tests.py
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

The bundled verifier runs checks 1–5 by default. To repeat Data Science's optional 500-record comparison, use the original handoff directory with its `reference_scores.csv` and run its verifier with `--data` pointing to the original `diabetic_data.csv`. The application package contains only the synthetic serving fixtures.

In a second PowerShell tab in the same project folder:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open [Streamlit](http://127.0.0.1:8501) and submit the prefilled sample. Expect **10.4% estimated risk**, **Below the follow-up threshold (16%)**, and an **11.4%** training-cohort reference. The original Windows results from Milestone 3 correspond to the provisional model.

## HTTP contract

| Route | Result |
|---|---|
| `GET /health` | Confirms that the model passed startup checks. |
| `POST /predict` | Accepts a JSON object with 13 required raw fields and 25 optional fields. Returns HTTP 200 on success, 422 with `{"ok":false,"errors":[...]}` for invalid or excluded inputs, or 503 for model unavailability. |
| `GET /docs` and `GET /openapi.json` | Interactive routes and machine-readable schema. |

Required fields are `time_in_hospital`, `num_lab_procedures`, `num_procedures`, `num_medications`, `number_outpatient`, `number_emergency`, `number_inpatient`, `number_diagnoses`, `age`, `admission_type_id`, `discharge_disposition_id`, `admission_source_id`, and `diag_1`. See `model_bundle/input_contract.csv` for all optional names and defaults, and `model_bundle/sample_request.json` for the full request.

The three ID fields are integer codes and `age` is an age-band string. Diagnosis strings accept ICD-9-CM codes or `?`. The helper excludes discharge IDs **11, 13, 14, 19, 20, 21** before scoring. The API accepts the six legacy keys listed in the team contract and drops them before forwarding the current fields. Unexpected keys, including patient identifiers, receive HTTP 422. The 19 December joint-test handoff limits the input categories to training values and revises the maxima for lab procedures (258), prior emergency visits (84), and prior inpatient stays (38). An expired or hospice discharge produces one explicit out-of-scope error. The service logs the model version on successful predictions. Successful responses include `risk_percent`, `threshold_percent`, `display`, and `display_text`. Streamlit renders the API’s structured headline, decision, and reference alongside the disclaimer. The reference is the training patients’ 30-day readmission rate from `model_config.json`.

Two fixtures serve different purposes:

| Check | Source | Expected result |
|---|---|---|
| T1 HTTP response | `sample_request.json` and `sample_response.json` | API probability `0.1044`, class 0, threshold `0.16` |
| Full-precision model reference | `manifest.json` | Probability `0.17273764312267303` within `1e-9`, class 1 at the recorded threshold |

## Joint test

Leave FastAPI running. Run `.\.venv\Scripts\python.exe check_api.py` to exercise T1–T5 and T7 over HTTP. It uses the Data Science request fixtures in `tests/inputs/` and also runs D1 (35.8%, at or above the threshold) and D2 (15.9%, below the threshold). D2 exercises the rule that a score below the threshold is rounded down when standard rounding would display it at the threshold. For excluded-discharge tests such as T3, submit the supplied JSON to `POST /predict` in Swagger. The Streamlit dropdown lists eligible discharge codes from the updated contract.

For T6, use only a local test copy of the release. Change `threshold` in `model_bundle/model_config.json` from `0.16` to `0.05`, save, and resubmit the prefilled T1 sample in Streamlit. Expect the same **10.4%** display and **At or above the follow-up threshold (5%): consider for follow-up.** The API returns class 1. Restore `0.16` and resubmit to confirm the below-threshold message and API class 0. The service rereads the configured threshold per request, so this check needs only the config edit. Keep contract changes or new model versions in a new handoff bundle and restart the app when adopting them.

## Data Science handback

- Route and schema: **POST /predict**. Follow `model_bundle/input_contract.csv`; the demo sends only current model-contract fields.
- Runtime: team-pinned model dependencies in `model_bundle/requirements-model.txt`, including scikit-learn **1.9.1** and XGBoost **3.2.0**. The Windows setup uses the team's Python **3.11** target.
- Joint test: run T1–T7 with the Data Science team and record shared sign-off separately.

Data Science collaborators: Ogheneughwe Godwin AKISE supplied the final fitted model and contract. KOUAME Koffi Fidèle independently rebuilt and verified the model and supplied the serving bundle and handoff checks.
