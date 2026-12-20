"""Check the Data Science hand-off readmission-ds-v1.2-final (team model) in your environment (Hospital Readmission Risk, AMDOR Analytics).

    pip install -r requirements-model.txt
    python verify_handoff.py                              checks 1 to 5
    python verify_handoff.py --data diabetic_data.csv     adds check 6 on 500 real raw records
Exit code 0 = all checks passed."""

# ===============================================================
# @title 0. Libraries, manifest, the prediction helper
# ===============================================================
import argparse, hashlib, json, sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import predict as P                            # noqa: E402  same code path as the API
import readmission_team as M                   # noqa: E402
import readmit_features as rf                  # noqa: E402  his feature step

MAN = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))
ok = True


def check(name, cond, detail=""):
    """Print PASS or FAIL for one check and remember any failure."""
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


ap = argparse.ArgumentParser()
ap.add_argument("--data", help="path to diabetic_data.csv (optional, enables check 6)")
args = ap.parse_args()

# ===============================================================
# @title 1. The file is the one Data Science exported (fingerprint)
# ===============================================================
check("1 checksum of readmission_pipeline.joblib (the delivered model)",
      hashlib.sha256((HERE / "readmission_pipeline.joblib").read_bytes()).hexdigest() == MAN["pipeline_sha256"])

# ===============================================================
# @title 2. The pipeline starts with the feature step (raw fields in)
# ===============================================================
check("2 pipeline loads, raw fields in", P.PIPE.steps[0][0] == "features" and rf.FINAL_INPUTS == M.RAW_FIELDS == MAN["raw_fields"],
      f"{len(M.RAW_FIELDS)} raw fields, {M.N_INPUTS} inputs")

# ===============================================================
# @title 3. Same answer as Data Science on the fictional reference record
# ===============================================================
p = float(P.score([MAN["reference"]["record"]])["probability_30_day"].iloc[0]); r = MAN["reference"]["probability_30_day"]
check("3 reference probability", abs(p - r) <= MAN["reference"]["tolerance"], f"got {p!r}, expected {r!r}")
check("3 decision rule probability >= threshold", int(p >= P.CONFIG["threshold"]) == MAN["reference"]["predicted_class"],
      f"threshold {P.CONFIG['threshold']} from model_config.json")

# ===============================================================
# @title 4. Out-of-scope and invalid requests are refused (ok: false)
# ===============================================================
rec = dict(MAN["reference"]["record"])
check("4 discharge 11 (expired) refused", not P.predict({**rec, "discharge_disposition_id": 11})["ok"])
check("4 value not allowed refused", not P.predict({**rec, "insulin": "Maybe"})["ok"])

# ===============================================================
# @title 5. Library versions match the pinned set
# ===============================================================
pins = dict(l.strip().split("==") for l in (HERE / "requirements-model.txt").read_text().splitlines() if "==" in l)
bad = {k: version(k) for k in pins if version(k) != pins[k]}
check("5 library versions as pinned", not bad, "all equal" if not bad else f"different: {bad}")

# ===============================================================
# @title 6. (optional) 500 real raw records give the stored probabilities
# ===============================================================
# The trees compute in 32-bit floating point: a batch agrees to about 1e-8; 1e-6 is far below any decision change.
if args.data:
    raw = pd.read_csv(args.data, dtype=str, keep_default_na=False)
    ref6 = pd.read_csv(HERE / "reference_scores.csv", dtype=str)
    got = P.score(raw.iloc[ref6["row_number"].astype(int).to_numpy()].reset_index(drop=True))["probability_30_day"].to_numpy()
    diff = abs(got - ref6["probability_30_day"].astype(float).to_numpy()).max()
    check("6 500 real records, same probabilities", diff <= 1e-6, f"largest difference {diff:.1e}")

print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
