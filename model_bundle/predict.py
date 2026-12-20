"""Prediction helper of the team readmission model readmission-ds-v1.2-final (AMDOR Analytics, Data Science track).

Contract: docs/API_CONTRACT.md (drafted by Ogheneughwe Godwin AKISE). Model: his delivered model file, 37 inputs, threshold 0.16.
    from predict import predict
    predict(request_dict)  ->  {"ok": true, "probability_readmit_30d": ..., "predicted_class": ..., "threshold": ...,
                                "message": ..., "model_version": ..., "disclaimer": ...}
                           or  {"ok": false, "errors": [...]}
A FastAPI route returns 200 when ok is true and 422 with the errors when it is false.
Shell: python predict.py sample_request.json"""

# ===============================================================
# @title 1. Libraries, the team module, the pipeline and the config (loaded once)
# ===============================================================
import json
import math
import sys
from pathlib import Path

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import readmit_features                        # noqa: E402,F401  his feature step: must be importable to load the model
import readmission_team as M                   # noqa: E402  raw fields and input checks

PIPE = joblib.load(HERE / "readmission_pipeline.joblib")
CONFIG_PATH = HERE / "model_config.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
DISCLAIMER = ("Learning prototype only. This estimate describes statistical associations in historical "
              "data and is not a diagnosis, treatment recommendation or clinical instruction.")


def load_config(path=CONFIG_PATH):
    """Read a config file (the app reads the threshold from it, never from the code)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ===============================================================
# @title 2. Validate one request: defaults, required fields, types, ranges, allowed values, scope
# ===============================================================
def validate(record, config=None):
    """Return (record with defaults, list of errors). An empty list means the record can be scored."""
    cfg = config or CONFIG
    rec = {**cfg["optional_defaults"], **record}                   # optional fields get their default
    errors = [f"missing field: {f}" for f in cfg["required"] if f not in record]
    for f, (lo, hi) in cfg["numeric_ranges"].items():              # numbers and their plausible range
        if f in rec:
            try:
                v = float(rec[f])
                if not lo <= v <= hi:
                    errors.append(f"{f}={v:g} outside allowed range {lo}-{hi}")
            except (TypeError, ValueError):
                errors.append(f"{f} must be a number")
    out_of_scope = str(rec.get("discharge_disposition_id")) in {
        str(code) for code in cfg["excluded_discharge_ids"]
    }
    for f, allowed in cfg["allowed_values"].items():               # categories the model knows
        if f == "discharge_disposition_id" and out_of_scope:
            continue
        if f in rec and str(rec[f]) not in allowed:
            errors.append(f"{f}='{rec[f]}' not in allowed values")
    if out_of_scope:
        errors.append("discharge_disposition_id is expired/hospice; out of scope for this model")
    return rec, errors


# ===============================================================
# @title 3. Predict one request (the API response)
# ===============================================================
def predict(record, config=None):
    """One request -> the response of the contract. The threshold comes from the config."""
    cfg = config or CONFIG
    rec, errors = validate(record, cfg)
    if errors:
        return {"ok": False, "errors": errors}
    p = float(PIPE.predict_proba(pd.DataFrame([rec])[M.RAW_FIELDS])[:, 1][0])
    th = cfg["threshold"]
    flag = int(p >= th)
    msg = ("Estimated risk is at or above the follow-up threshold." if flag
           else "Estimated risk is below the follow-up threshold.")
    # Apply the Data Science display formatting to the unrounded score.
    risk_pct, th_pct = round(100 * p, 1), round(100 * th, 1)
    if not flag and risk_pct >= th_pct:
        # Keep the displayed risk below the displayed threshold for this case.
        risk_pct = math.floor(1000 * p) / 10
    ref = cfg.get("reference_rate")
    decision = (f"At or above the follow-up threshold ({th_pct:g}%): consider for follow-up." if flag
                else f"Below the follow-up threshold ({th_pct:g}%).")
    display = {
        "headline": f"Estimated 30-day readmission risk: {risk_pct:.1f}%",
        "decision": decision,
        "reference": f"Average for all discharges: {100 * ref:.1f}%." if ref is not None else None,
    }
    display_text = " ".join([display["headline"] + "."] + [
        value for value in (display["decision"], display["reference"]) if value
    ])
    return {"ok": True, "probability_readmit_30d": round(p, 4), "predicted_class": flag, "threshold": th,
            "message": msg, "model_version": cfg["model_version"], "risk_percent": risk_pct,
            "threshold_percent": th_pct, "display": display, "display_text": display_text,
            "disclaimer": DISCLAIMER}


# ===============================================================
# @title 4. Score a batch at full precision (used by verify_handoff.py and for files)
# ===============================================================
def score(records) -> pd.DataFrame:
    """Many records (list of dicts or DataFrame) -> full-precision probability and flag. Invalid records raise."""
    raw = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    raw = raw.assign(**{k: raw[k] if k in raw else v for k, v in CONFIG["optional_defaults"].items()})
    problems = M.check_raw(raw)
    if problems:
        raise ValueError("; ".join(problems))
    p = PIPE.predict_proba(raw[M.RAW_FIELDS])[:, 1]
    return pd.DataFrame({"probability_30_day": p, "flag": (p >= CONFIG["threshold"]).astype(int)}, index=raw.index)


if __name__ == "__main__":
    print(json.dumps(predict(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))), indent=2))
