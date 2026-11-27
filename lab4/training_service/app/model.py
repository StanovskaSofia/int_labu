"""Data loading, pipelines, evaluation and statistics."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "ames_train.csv"

NUMERIC = ["GrLivArea", "TotalBsmtSF", "GarageArea", "YearBuilt", "OverallQual"]
CATEGORICAL = ["MSZoning"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "SalePrice"
SEED = 42


def load_training_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    df = df[FEATURES + [TARGET]].dropna(subset=[TARGET]).reset_index(drop=True)
    df[NUMERIC] = df[NUMERIC].astype("float64")
    return df


def build_ridge() -> Pipeline:
    """Baseline: the Ridge pipeline of the current system."""
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUMERIC),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    return Pipeline([("preprocess", prep), ("regressor", Ridge(alpha=1.0))])


def build_model(params: dict) -> Pipeline:
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([
        ("prep", prep),
        ("model", TransformedTargetRegressor(
            regressor=XGBRegressor(**params, random_state=SEED),
            func=np.log1p,
            inverse_func=np.expm1,
        )),
    ])


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "r2": float(r2_score(y, pred)),
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(root_mean_squared_error(y, pred)),
        "mape": float(mean_absolute_percentage_error(y, pred)),
    }


def compute_stats(df: pd.DataFrame) -> dict:
    y = df[TARGET]
    return {
        "rows": int(len(df)),
        "missing_fraction": {c: float(df[c].isna().mean()) for c in FEATURES},
        "numeric": df[NUMERIC].describe().round(4).to_dict(),
        "categorical": {c: df[c].value_counts().to_dict() for c in CATEGORICAL},
        "target": {
            "mean": float(y.mean()),
            "std": float(y.std()),
            "skew_raw": float(y.skew()),
            "skew_log1p": float(np.log1p(y).skew()),
        },
    }