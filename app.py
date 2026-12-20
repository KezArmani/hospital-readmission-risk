import os

import httpx
import streamlit as st
from pydantic import ValidationError

from schemas import CONTRACT, CONFIG, SAMPLE_REQUEST, PredictionError, PredictionResponse

API_URL = os.getenv("READMISSION_API_URL", "http://127.0.0.1:8000").rstrip("/")
LABELS = {
    "time_in_hospital": "Length of stay (days)",
    "num_lab_procedures": "Laboratory procedures",
    "num_procedures": "Other procedures",
    "num_medications": "Medications",
    "number_outpatient": "Prior outpatient visits",
    "number_emergency": "Prior emergency visits",
    "number_inpatient": "Prior inpatient stays",
    "number_diagnoses": "Recorded diagnoses",
    "age": "Age band",
    "admission_type_id": "Admission type ID",
    "discharge_disposition_id": "Discharge disposition ID",
    "admission_source_id": "Admission source ID",
    "diag_1": "Primary diagnosis (ICD-9-CM)",
    "diag_2": "Secondary diagnosis (ICD-9-CM)",
    "diag_3": "Additional diagnosis (ICD-9-CM)",
    "A1Cresult": "HbA1c result",
    "medical_specialty": "Medical specialty",
}


def render_field(name: str):
    spec = CONTRACT["properties"][name]
    value = SAMPLE_REQUEST[name]
    label = LABELS.get(name, name)
    if spec["type"] == "number":
        return st.number_input(label, spec["minimum"], spec["maximum"], value, key=name)
    if "enum" in spec:
        options = spec["enum"]
        return st.selectbox(label, options, index=options.index(value), key=name)
    return st.text_input(label, value=value, key=name, help=spec.get("description"))


def show_prediction(payload: dict) -> None:
    try:
        with st.spinner("Scoring the synthetic encounter…"):
            response = httpx.post(f"{API_URL}/predict", json=payload, timeout=10, trust_env=False)
    except httpx.RequestError:
        st.error("Could not reach FastAPI. Check that the API is running.")
        return

    try:
        if not response.is_success:
            for error in PredictionError.model_validate_json(response.content).errors:
                st.error(error)
            return
        result = PredictionResponse.model_validate_json(response.content)
    except ValidationError:
        st.error("The prediction API returned an unexpected response.")
        return

    st.subheader(result.display.headline)
    st.write(result.display.decision)
    if result.display.reference:
        st.caption(result.display.reference)
    st.info(result.disclaimer)
    st.caption(f"Model version {result.model_version}")


st.set_page_config(page_title="Hospital Readmission Prototype", page_icon="🏥")
st.title("Hospital Readmission Prototype")
st.caption("30-day readmission research demo. Use synthetic encounters only.")
use_defaults = st.checkbox("Use model defaults for optional fields")

with st.form("synthetic_encounter"):
    st.subheader("Required encounter details")
    required = CONFIG["required"]
    left, right = st.columns(2)
    with left:
        payload = {name: render_field(name) for name in required[:8]}
    with right:
        payload.update({name: render_field(name) for name in required[8:]})
    if not use_defaults:
        with st.expander("Optional encounter details and medications"):
            payload.update({name: render_field(name) for name in CONFIG["optional_defaults"]})
    submitted = st.form_submit_button("Run model prediction", type="primary")

if submitted:
    show_prediction(payload)
