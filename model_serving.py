import hashlib
import importlib.metadata
import math
from dataclasses import dataclass
from types import ModuleType

from schemas import CONFIG, MANIFEST, MODEL_DIR, SAMPLE_REQUEST, SAMPLE_RESPONSE, PredictionResponse


@dataclass(frozen=True)
class Predictor:
    helper: ModuleType

    def predict(self, payload: dict) -> dict:
        # Read only the runtime threshold on each call. Other contract settings
        # are loaded with the application and remain tied to the serving schema.
        config = self.helper.load_config()
        threshold = config["threshold"]
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError("The threshold must be a finite number between zero and one.")
        if config["model_version"] != CONFIG["model_version"]:
            raise ValueError("Restart with the matching model bundle when the model version changes.")
        return self.helper.predict(payload, config={**CONFIG, "threshold": threshold})


def load_predictor() -> Predictor:
    model_file = MODEL_DIR / "readmission_pipeline.joblib"
    if MANIFEST["pipeline_file"] != model_file.name or CONFIG["model_file"] != model_file.name:
        raise ValueError("The manifest and config must identify the packaged model.")
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if digest != MANIFEST["pipeline_sha256"] or digest != CONFIG["model_sha256"]:
        raise ValueError("Model SHA-256 differs from the handoff.")
    if CONFIG["model_version"] != MANIFEST["model_version"]:
        raise ValueError("Model version differs between the manifest and config.")
    for line in (MODEL_DIR / "requirements-model.txt").read_text().splitlines():
        pin = line.strip()
        if pin and not pin.startswith("#"):
            package, expected = pin.split("==")
            if importlib.metadata.version(package) != expected:
                raise ValueError(f"Serving requires {package}=={expected}.")

    # The trusted Data Science helper imports the bundled transformer and loads
    # Joblib during import. The checksum and environment are verified first.
    from model_bundle import predict as helper

    if helper.M.RAW_FIELDS != MANIFEST["raw_fields"] or helper.PIPE.steps[0][0] != "features":
        raise ValueError("Pipeline feature step or raw field order differs from the manifest.")
    ref = MANIFEST["reference"]
    probability = float(helper.score([ref["record"]])["probability_30_day"].iloc[0])
    if not math.isclose(probability, ref["probability_30_day"], rel_tol=0, abs_tol=ref["tolerance"]):
        raise ValueError("Full-precision reference probability differs from the handoff.")

    baseline_config = {**CONFIG, "threshold": MANIFEST["threshold_record"]["threshold"]}
    if int(probability >= baseline_config["threshold"]) != ref["predicted_class"]:
        raise ValueError("Reference class differs at the recorded handoff threshold.")
    if helper.predict(SAMPLE_REQUEST, config=baseline_config) != SAMPLE_RESPONSE:
        raise ValueError("Packaged T1 response differs from the handoff.")
    PredictionResponse.model_validate(helper.predict(SAMPLE_REQUEST, config=CONFIG))
    return Predictor(helper)
