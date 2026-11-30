from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse

from api.schemas import CustomerFeatures, PredictionResponse
from src.predict import ChurnPredictor

predictor = ChurnPredictor()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    if predictor.model_path.exists():
        predictor.load()
    yield


app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description="Production MLOps inference service for customer churn risk scoring.",
    version="0.1.0",
    lifespan=lifespan,
)

@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict[str, bool]:
    if not predictor.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"ready": True}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    if not predictor.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    result = predictor.predict_one(customer.model_dump())
    return PredictionResponse(**result)