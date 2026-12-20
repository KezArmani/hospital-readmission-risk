import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, create_model

MODEL_DIR = Path(__file__).resolve().parent / "model_bundle"
CONFIG = json.loads((MODEL_DIR / "model_config.json").read_text(encoding="utf-8"))
MANIFEST = json.loads((MODEL_DIR / "manifest.json").read_text(encoding="utf-8"))
CONTRACT = json.loads((MODEL_DIR / "input_schema.json").read_text(encoding="utf-8"))
SAMPLE_REQUEST = json.loads((MODEL_DIR / "sample_request.json").read_text(encoding="utf-8"))
SAMPLE_RESPONSE = json.loads((MODEL_DIR / "sample_response.json").read_text(encoding="utf-8"))


def allowed_value(choices: list):
    def validate(value):
        if value not in choices:
            raise ValueError("value not in allowed values")
        return value

    return AfterValidator(validate)


def build_request_schema() -> type[BaseModel]:
    fields = {}
    for name, spec in CONTRACT["properties"].items():
        data_type = spec["type"]
        annotation = {"number": float, "integer": int, "string": str}[data_type]
        choices = spec.get("enum")
        constraints = {}

        if data_type == "number":
            constraints = {"ge": spec["minimum"], "le": spec["maximum"], "allow_inf_nan": False}
        elif choices:
            # Retain the declared JSON type and publish the exact enum in OpenAPI.
            validation_choices = choices
            if name == "discharge_disposition_id":
                # Let the prediction helper return the explicit scope error.
                validation_choices = [*choices, *CONFIG["excluded_discharge_ids"]]
            annotation = Annotated[annotation, allowed_value(validation_choices)]
            constraints["json_schema_extra"] = {"enum": choices}
        elif name in {"diag_1", "diag_2", "diag_3"}:
            constraints["pattern"] = r"^(?:\?|[0-9]{1,3}(?:\.[0-9]{1,2})?|[VE][0-9]{2,3}(?:\.[0-9]{1,2})?)$"

        default = ... if name in CONTRACT["required"] else spec.get("default")
        fields[name] = (annotation, Field(default, description=spec.get("description"), **constraints))

    return create_model(
        "ReadmissionRequest",
        __config__=ConfigDict(extra="forbid", strict=True, json_schema_extra={"examples": [SAMPLE_REQUEST]}),
        **fields,
    )


ReadmissionRequest = build_request_schema()


class PredictionDisplay(BaseModel):
    headline: str
    decision: str
    reference: str | None


class PredictionResponse(BaseModel):
    ok: Literal[True]
    probability_readmit_30d: float = Field(ge=0, le=1)
    predicted_class: Literal[0, 1]
    threshold: float = Field(ge=0, le=1)
    message: str
    model_version: str
    risk_percent: float = Field(ge=0, le=100)
    threshold_percent: float = Field(ge=0, le=100)
    display: PredictionDisplay
    display_text: str
    disclaimer: str


class PredictionError(BaseModel):
    ok: Literal[False] = False
    errors: list[str]
