"""API HTTP con GET /health y POST /predict.

Uso: uvicorn src.api:app --reload
"""
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError

from src.common import Patient, load_config, load_model, log_inference, predict

cfg = load_config()
app = FastAPI(title="Heart Disease API")

try:
    pipeline, version = load_model(cfg)
    load_error = None
except FileNotFoundError as e:
    pipeline, version, load_error = None, None, str(e)


@app.get("/health")
def health():
    if pipeline is None:
        raise HTTPException(status_code=503, detail=load_error)
    return {"status": "ok", "model_version": version}


@app.post("/predict")
def predict_one(patient: Patient):
    if pipeline is None:
        log_inference(cfg, "api", None, 1, 1)
        raise HTTPException(status_code=503, detail=load_error)
    result = predict(pipeline, version, [patient.model_dump()])[0]
    log_inference(cfg, "api", version, 1, 0)
    return result


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    """Registra la petición inválida (sin sus valores) y devuelve el error 422 de FastAPI."""
    log_inference(cfg, "api", version, 1, 1)
    return await request_validation_exception_handler(request, exc)
