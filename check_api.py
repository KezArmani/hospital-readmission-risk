"""Run the team's synthetic scenarios against the running FastAPI service."""
import json
from pathlib import Path

import httpx

from schemas import CONFIG, SAMPLE_REQUEST, SAMPLE_RESPONSE

FIXTURES = Path(__file__).resolve().parent / "tests" / "inputs"


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def assert_error(client: httpx.Client, payload: dict, expected: str) -> list[str]:
    response = client.post("/predict", json=payload)
    assert response.status_code == 422, response.text
    result = response.json()
    assert result["ok"] is False and any(expected in error for error in result["errors"]), result
    return result["errors"]


def main() -> None:
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=10, trust_env=False) as client:
        health = client.get("/health").raise_for_status().json()
        assert health["model_version"] == CONFIG["model_version"]

        full = client.post("/predict", json=fixture("T1_happy_path")).raise_for_status().json()
        assert full == SAMPLE_RESPONSE, full
        print("PASS T1 full sample response")

        assert_error(client, fixture("T2_missing_diag_1"), "missing field: diag_1")
        print("PASS T2 missing required field")
        out_of_scope = fixture("T3_out_of_scope_disposition_11")
        for code in CONFIG["excluded_discharge_ids"]:
            errors = assert_error(client, {**out_of_scope, "discharge_disposition_id": code}, "expired/hospice")
            assert len(errors) == 1, errors
        print("PASS T3 all excluded discharge codes")
        assert_error(client, fixture("T4_wrong_type_number_inpatient"), "number_inpatient must be a number")
        print("PASS T4 wrong numeric type")

        required = fixture("T5_required_fields_only")
        minimal = client.post("/predict", json=required).raise_for_status().json()
        explicit = client.post("/predict", json={**CONFIG["optional_defaults"], **required}).raise_for_status().json()
        assert minimal == explicit and minimal["ok"] is True
        print("PASS T5 required-only request uses the model defaults")
        assert full["disclaimer"] and minimal["disclaimer"]
        print("PASS T7 disclaimer included")

        for name, expected_class, risk, decision in (
            ("D1_above_threshold_display", 1, 35.8, "At or above the follow-up threshold (16%): consider for follow-up."),
            ("D2_near_threshold_rounding", 0, 15.9, "Below the follow-up threshold (16%)."),
        ):
            result = client.post("/predict", json=fixture(name)).raise_for_status().json()
            assert (result["predicted_class"], result["risk_percent"], result["display"]["decision"]) == (
                expected_class, risk, decision,
            ), result
            print(f"PASS {name}: {risk:.1f}%")

        assert_error(client, {**SAMPLE_REQUEST, "patient_nbr": "synthetic-identifier"}, "patient_nbr")
        assert_error(client, {**SAMPLE_REQUEST, "insulin": "Maybe"}, "insulin")
        assert_error(client, {**SAMPLE_REQUEST, "tolbutamide": "Up"}, "tolbutamide")
        assert_error(client, {**SAMPLE_REQUEST, "admission_source_id": 12}, "admission_source_id")
        for name in ("num_lab_procedures", "number_emergency", "number_inpatient"):
            maximum = CONFIG["numeric_ranges"][name][1]
            assert_error(client, {**SAMPLE_REQUEST, name: maximum + 1}, name)
        print("PASS updated numeric limits, category lists and unknown-key validation")
        print("For T6, follow the config-only threshold test in README.md.")


if __name__ == "__main__":
    main()
