"""Train the model and persist the resulting artifact."""

from pathlib import Path

import joblib
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from .model import (
    CAT,
    NUM,
    TARGET,
    load_training_data,
    train_model,
)


ARTIFACTS = (
    Path(__file__).resolve().parent.parent
    / "artifacts"
)


def main() -> None:
    """Train the model, evaluate it on train/test data, and persist the artifact."""

    df = load_training_data()

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
    )

    model = train_model(train_df)

    train_predictions = model.predict(
        train_df[NUM + CAT]
    )

    test_predictions = model.predict(
        test_df[NUM + CAT]
    )

    train_r2 = r2_score(
        train_df[TARGET],
        train_predictions,
    )

    train_mae = mean_absolute_error(
        train_df[TARGET],
        train_predictions,
    )

    test_r2 = r2_score(
        test_df[TARGET],
        test_predictions,
    )

    test_mae = mean_absolute_error(
        test_df[TARGET],
        test_predictions,
    )

    print(
        f"[train] Ames train: "
        f"R2={train_r2:.4f}, MAE={train_mae:.0f} USD"
    )

    print(
        f"[train] Ames test: "
        f"R2={test_r2:.4f}, MAE={test_mae:.0f} USD"
    )

    ARTIFACTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact_path = ARTIFACTS / "model.pkl"

    joblib.dump(
        model,
        artifact_path,
    )

    print(
        f"[train] artifact persisted: {artifact_path}"
    )


if __name__ == "__main__":
    main()