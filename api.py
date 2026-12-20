import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from model_serving import load_predictor
from schemas import CONFIG, PredictionError, PredictionResponse, ReadmissionRequest

logger = logging.getLogger("uvicorn.error")


def error_response(status: int, errors: list[str]) -> JSONResponse:
    return JSONResponse(status_code=status, content=PredictionError(errors=errors).model_dump())


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = None
    try:
        app.state.predictor = load_predictor()
    except Exception:
        logger.exception("Model startup verification failed.")
    yield


app = FastAPI(title="Hospital Readmission Research Prototype", version="0.4.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = []
    for issue in exc.errors():
        field = ".".join(str(part) for part in issue["loc"][1:]) or "request body"
        if issue["type"] == "missing":
            message = f"missing field: {field}"
        elif issue["type"] == "float_type":
            message = f"{field} must be a number"
        else:
            message = f"{field}: {issue['msg']}"
        errors.append(message)
    return error_response(422, errors)


@app.get("/health", responses={503: {"model": PredictionError}})
def health(request: Request):
    if request.app.state.predictor is None:
        return error_response(503, ["Model unavailable. Check the FastAPI terminal."])
    return {"status": "ok", "mode": "live", "model_version": CONFIG["model_version"]}


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={422: {"model": PredictionError}, 503: {"model": PredictionError}},
)
def predict(payload: ReadmissionRequest, request: Request):
    predictor = request.app.state.predictor
    if predictor is None:
        return error_response(503, ["Model unavailable. Check the FastAPI terminal."])

    # The six documented legacy keys can be supplied, but only the 38 current
    # fields may be forwarded to the prediction helper.
    data = payload.model_dump(exclude_unset=True, include=set(CONFIG["raw_fields"]))
    try:
        result = predictor.predict(data)
        if not result["ok"]:
            return error_response(422, result["errors"])
        prediction = PredictionResponse.model_validate(result)
    except Exception:
        logger.error("Prediction could not be produced for the configured model.")
        return error_response(503, ["Prediction unavailable. Check the FastAPI terminal."])
    logger.info("Prediction completed model_version=%s", prediction.model_version)
    return prediction
