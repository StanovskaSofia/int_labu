"""Train baseline + XGBoost (Optuna), log to MLflow, register @prod."""

import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.data
import mlflow.sklearn
import numpy as np
import optuna
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.model_selection import cross_val_score, train_test_split

from .model import (
    DATA_PATH, FEATURES, SEED, TARGET,
    build_model, build_ridge, compute_stats, evaluate, load_training_data,
)

MODEL_NAME = "house-price"
N_TRIALS = 20


def main() -> None:
    mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])

    df = load_training_data()
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED)
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_test, y_test = test_df[FEATURES], test_df[TARGET]

    # R2.1: baseline under identical conditions
    with mlflow.start_run(run_name="ridge-baseline"):
        ridge = build_ridge().fit(X_train, y_train)
        base_metrics = evaluate(ridge, X_test, y_test)
        mlflow.log_param("alpha", 1.0)
        mlflow.log_metrics(base_metrics)
        mlflow.sklearn.log_model(
            ridge, name="model",
            signature=infer_signature(X_train, ridge.predict(X_train)),
        )
    print(f"[train] baseline ridge hold-out: {base_metrics}")

    # R2.4/R2.5: Optuna, parent run + nested child run per trial
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
        }
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(params)
            cv_r2 = float(cross_val_score(
                build_model(params), X_train, y_train, cv=5, scoring="r2"
            ).mean())
            mlflow.log_metric("cv_r2", cv_r2)
        return cv_r2

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)
    )
    with mlflow.start_run(run_name="optuna-search"):
        study.optimize(objective, n_trials=N_TRIALS)
        mlflow.log_metric("best_cv_r2", study.best_value)
    print(f"[train] best cv_r2={study.best_value:.4f} params={study.best_params}")

    # R2.6-R2.11: final run
    with mlflow.start_run(run_name="xgboost-final") as run:
        # R2.8: dataset as run input (digest visible in run card)
        dataset = mlflow.data.from_pandas(
            train_df, source=str(DATA_PATH), targets=TARGET, name="ames_train"
        )
        mlflow.log_input(dataset, context="train")

        final_model = build_model(study.best_params)
        final_model.fit(X_train, y_train)
        mlflow.log_params(study.best_params)
        final_metrics = evaluate(final_model, X_test, y_test)
        mlflow.log_metrics(final_metrics)

        # R2.9: descriptive statistics
        stats = compute_stats(train_df)
        mlflow.log_dict(stats, "data_stats.json")
        mlflow.log_metrics({
            "rows": stats["rows"],
            "target_skew_raw": stats["target"]["skew_raw"],
            "target_skew_log1p": stats["target"]["skew_log1p"],
        })
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].hist(y_train, bins=40)
        ax[0].set_title("SalePrice")
        ax[1].hist(np.log1p(y_train), bins=40)
        ax[1].set_title("log1p(SalePrice)")
        mlflow.log_figure(fig, "target_distributions.png")
        plt.close(fig)

        # R2.10: reference sample
        with tempfile.TemporaryDirectory() as d:
            ref_path = Path(d) / "reference_data.parquet"
            X_train.to_parquet(ref_path)
            mlflow.log_artifact(str(ref_path))

        # R2.7: single sklearn artifact with inferred signature
        signature = infer_signature(X_train, final_model.predict(X_train))
        mlflow.sklearn.log_model(final_model, name="model", signature=signature)

        # R2.11: register + alias
        version = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME)
        MlflowClient().set_registered_model_alias(MODEL_NAME, "prod", version.version)

    print(f"[train] final xgboost hold-out: {final_metrics}")
    print(f"[train] registered {MODEL_NAME} v{version.version}, alias @prod")


if __name__ == "__main__":
    main()