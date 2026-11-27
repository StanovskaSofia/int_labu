"""Forecast API: serves the model resolved from the MLflow registry."""
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from .obs import log_event
import mlflow
import mlflow.artifacts
import mlflow.pyfunc
import numpy as np
import pandas as pd
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from mlflow import MlflowClient

from .schemas import PredictRequest, PredictResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("forecast-api")

MODEL_NAME = os.getenv("MODEL_NAME", "house-price")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "prod")

NUM = ["GrLivArea", "TotalBsmtSF", "GarageArea", "YearBuilt", "OverallQual"]
CAT = ["MSZoning"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    try:
        mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        app.state.model = mlflow.pyfunc.load_model(uri)
        app.state.model_version = str(mv.version)
        stats_path = mlflow.artifacts.download_artifacts(
            run_id=mv.run_id, artifact_path="data_stats.json"
        )
        app.state.data_stats = json.loads(Path(stats_path).read_text())
    except Exception as exc:
        logger.error("Cannot resolve %s from the registry: %s", uri, exc)
        raise RuntimeError(f"Model alias '{uri}' is not resolvable: {exc}") from exc

    logger.info("Loaded %s (version %s)", uri, app.state.model_version)
    yield
    app.state.model = None


app = FastAPI(title="Forecast API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.model_version}

@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/model/data-stats")
def data_stats():
    """Descriptive statistics of the served model version (from the registry)."""
    return app.state.data_stats


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    t0 = time.perf_counter()

    df = pd.DataFrame([{
        "GrLivArea": req.gr_liv_area,
        "TotalBsmtSF": req.total_bsmt_sf,
        "GarageArea": req.garage_area,
        "YearBuilt": req.year_built,
        "OverallQual": req.overall_qual,
        "MSZoning": req.ms_zoning,
    }])
    df[NUM] = df[NUM].astype("float64")  

    price = float(np.asarray(app.state.model.predict(df[NUM + CAT]))[0])
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    log_event("predict", predicted_price=price, latency_ms=latency_ms,
              model_version=app.state.model_version)

    return PredictResponse(
        predicted_price=price,
        model_version=app.state.model_version,
        latency_ms=latency_ms,
    )