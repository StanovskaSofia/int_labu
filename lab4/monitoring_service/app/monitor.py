"""Periodic data drift monitoring (Evidently) logged to MLflow."""
import logging
import os
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import mlflow
import mlflow.artifacts
import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from mlflow import MlflowClient
from sqlalchemy import URL, create_engine, text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("monitor")

MODEL_NAME = os.getenv("MODEL_NAME", "house-price")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "prod")
INTERVAL = int(os.getenv("MONITOR_INTERVAL_SECONDS", "3600"))
THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.5"))
EXPERIMENT = "house-price-monitoring"

NUMERIC = ["GrLivArea", "TotalBsmtSF", "GarageArea", "YearBuilt", "OverallQual"]
CATEGORICAL = ["MSZoning"]

QUERY = text(
    'SELECT gr_liv_area AS "GrLivArea", total_bsmt_sf AS "TotalBsmtSF", '
    'garage_area AS "GarageArea", year_built AS "YearBuilt", '
    'overall_qual AS "OverallQual", ms_zoning AS "MSZoning" '
    "FROM orders WHERE created_at >= :since"
)


def read_secret(name: str) -> str:
    return Path(f"/run/secrets/{name}").read_text().strip()


def get_engine():
    url = URL.create(
        "postgresql+psycopg",
        username=os.getenv("POSTGRES_USER"),
        password=read_secret("db_password"),
        host=os.getenv("POSTGRES_HOST", "postgres"),
        port=5432,
        database=os.getenv("POSTGRES_DB"),
    )
    return create_engine(url, pool_pre_ping=True)


def run_job(engine) -> None:
    mlflow.set_experiment(EXPERIMENT)

    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    ref_path = mlflow.artifacts.download_artifacts(
        run_id=mv.run_id, artifact_path="reference_data.parquet"
    )
    reference = pd.read_parquet(ref_path)

    since = datetime.now(timezone.utc) - timedelta(hours=24)
    with engine.connect() as conn:
        current = pd.read_sql(QUERY, conn, params={"since": since})

    if current.empty:
        logger.info("No orders in the last 24h - skipping")
        return

    reference[NUMERIC] = reference[NUMERIC].astype("float64")
    current[NUMERIC] = current[NUMERIC].astype("float64")

    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=reference,
        current_data=current,
        column_mapping=ColumnMapping(
            numerical_features=NUMERIC, categorical_features=CATEGORICAL
        ),
    )
    result = report.as_dict()["metrics"][0]["result"]
    share = float(result["share_of_drifted_columns"])
    drifted = int(result["number_of_drifted_columns"])

    with mlflow.start_run(run_name="drift-check"):
        mlflow.set_tag("model_version", str(mv.version))
        mlflow.log_metrics({
            "drift_share": share,
            "drifted_features": drifted,
            "current_rows": len(current),
        })
        with tempfile.TemporaryDirectory() as d:
            html = Path(d) / "drift_report.html"
            js = Path(d) / "drift_report.json"
            report.save_html(str(html))
            report.save_json(str(js))
            mlflow.log_artifact(str(html))
            mlflow.log_artifact(str(js))
        if share > THRESHOLD:
            mlflow.set_tag("drift_alert", "true")
            logger.warning(
                "DRIFT ALERT: share=%.2f > threshold=%.2f", share, THRESHOLD
            )

    logger.info(
        "drift check done: share=%.2f drifted=%d rows=%d",
        share, drifted, len(current),
    )


def main() -> None:
    engine = get_engine()
    while True:
        try:
            run_job(engine)
        except Exception:
            logger.exception("monitoring job failed")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()