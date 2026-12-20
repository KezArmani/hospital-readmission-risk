"""Integration tests T1 to T7 of the API contract (docs/API_CONTRACT.md), run against predict.py.
Tests drafted by Ogheneughwe Godwin AKISE (joint review), for the team model readmission-ds-v1.2-final (T1 = 0.1044).

    python run_integration_tests.py          exit code 0 = all tests passed"""
# ===============================================================
# @title 0. The prediction helper and the sample request/response
# ===============================================================
import copy, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import predict as P                            # noqa: E402

REQ = json.loads((HERE / "sample_request.json").read_text(encoding="utf-8"))
RESP = json.loads((HERE / "sample_response.json").read_text(encoding="utf-8"))
ok = True


def test(name, cond, detail=""):
    """Print PASS or FAIL for one test and remember any failure."""
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


# T1 happy path: the sample request gives the sample response
r = P.predict(REQ)
test("T1 happy path", r == RESP, f"probability {r.get('probability_readmit_30d')}, class {r.get('predicted_class')}, "
     f"threshold {r.get('threshold')}, version {r.get('model_version')}")
# T2 missing required field
r = P.predict({k: v for k, v in REQ.items() if k != "diag_1"})
test("T2 missing required field", not r["ok"] and "missing field: diag_1" in r["errors"], "; ".join(r.get("errors", [])))
# T3 out of scope
r = P.predict({**REQ, "discharge_disposition_id": 11})
test("T3 out of scope", not r["ok"] and any("expired/hospice" in e for e in r["errors"]))
# T4 wrong type
r = P.predict({**REQ, "number_inpatient": "abc"})
test("T4 wrong type", not r["ok"] and "number_inpatient must be a number" in r["errors"])
# T5 required fields only: defaults applied
r = P.predict({k: REQ[k] for k in P.CONFIG["required"]})
test("T5 optional fields (defaults)", r["ok"], f"probability {r.get('probability_readmit_30d')}")
# T6 threshold read from the config, never hard-coded
cfg = copy.deepcopy(P.CONFIG); cfg["threshold"] = 0.05
r = P.predict(REQ, config=cfg)
test("T6 threshold from model_config.json", r["threshold"] == 0.05 and r["predicted_class"] == int(r["probability_readmit_30d"] >= 0.05))
# T7 disclaimer present in every successful answer
test("T7 disclaimer returned", all(P.predict(x)["disclaimer"] for x in (REQ, {k: REQ[k] for k in P.CONFIG["required"]})))

print("ALL INTEGRATION TESTS PASSED" if ok else "SOME INTEGRATION TESTS FAILED")
sys.exit(0 if ok else 1)
