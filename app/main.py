"""Serve the saved order models and the Part D support assistant."""

from contextlib import asynccontextmanager
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

from fastapi import FastAPI, Request
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime, StringConstraints
from sklearn.preprocessing import FunctionTransformer

from app.support_answer import support_response
from mlops.monitoring import Monitor, eta_confidence
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, ORDER_INPUTS, build_features

MODELS = Path(__file__).resolve().parents[1] / "models"


class OrderInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    restaurant_id: int = Field(gt=0)
    order_ts: NaiveDatetime
    city: Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(gt=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class SupportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


def load_pipeline(filename):
    path = MODELS / filename
    pipeline = joblib.load(path)
    first = pipeline.steps[0][1]
    if (not isinstance(first, FunctionTransformer) or first.func is not build_features
            or not isinstance((first.kw_args or {}).get("freq_counts"), dict)):
        raise RuntimeError(f"{filename} is missing the fitted feature builder")
    with path.open("rb") as artifact:
        version = file_digest(artifact, "sha256").hexdigest()
    return pipeline, version


@asynccontextmanager
async def lifespan(app):
    app.state.eta, app.state.eta_version = load_pipeline("eta_pipeline.joblib")
    app.state.cancel, app.state.cancel_version = load_pipeline("cancel_pipeline.joblib")
    config = json.loads((MODELS / "cancel_threshold.json").read_text(encoding="utf-8"))
    app.state.cancel_threshold = float(config["threshold"])
    if not 0 <= app.state.cancel_threshold <= 1:
        raise ValueError("Saved cancellation threshold must be between zero and one")
    app.state.cancel_name = config["model"]
    app.state.monitor = Monitor()
    yield


app = FastAPI(title="Zomato Order Intelligence", lifespan=lifespan)


@app.middleware("http")
async def monitor_predictions(request: Request, call_next):
    path = request.url.path
    if request.method != "POST" or path not in ("/predict/eta", "/predict/cancel-risk"):
        return await call_next(request)
    state = request.app.state
    version = state.eta_version if path == "/predict/eta" else state.cancel_version
    prediction = confidence = None
    start = perf_counter()
    try:
        response = await call_next(request)
        if response.status_code == 200:
            prediction, confidence = request.state.measurement
        return response
    finally:
        state.monitor.record(path, version, prediction, confidence, (perf_counter() - start) * 1000)


@app.get("/")
def welcome():
    return {"message": "Welcome to the Zomato Order Intelligence API."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    state = request.app.state
    features = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    return {"order_inputs": list(ORDER_INPUTS), "models": {
        "eta": {"name": type(state.eta.steps[-1][1]).__name__,
                "version": state.eta_version, "features": features},
        "cancel_risk": {"name": state.cancel_name, "version": state.cancel_version, "features": features},
    }}


@app.post("/predict/eta")
def predict_eta(order: OrderInput, request: Request):
    state = request.app.state
    minutes = state.eta.predict(pd.DataFrame([order.model_dump()]))[0]
    request.state.measurement = float(minutes), eta_confidence(order, state.eta)
    return {"eta_minutes": float(minutes), "model_version": state.eta_version}


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderInput, request: Request):
    state = request.app.state
    probability = float(state.cancel.predict_proba(pd.DataFrame([order.model_dump()]))[0, 1])
    flag = int(probability >= state.cancel_threshold)
    request.state.measurement = flag, abs(probability - state.cancel_threshold)
    return {"cancel_probability": probability, "flag": flag,
            "threshold": state.cancel_threshold, "model_version": state.cancel_version}


@app.post("/support/ask")
def ask_support(body: SupportInput):
    return support_response(body.question)
