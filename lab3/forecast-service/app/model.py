"""Definition of the model and preprocessing pipeline for Ames Housing."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "ames_train.csv"
)

# Internal feature names used by the model.
# These names match the API-to-model contract.
NUM = [
    "GrLivArea",
    "TotalBsmtSF",
    "GarageArea",
    "YearBuilt",
    "OverallQual",
]

CAT = ["MSZoning"]
TARGET = "SalePrice"


def load_training_data() -> pd.DataFrame:
    """Load and validate the Ames Housing training dataset."""

    df = pd.read_csv(DATA_PATH)

    # Remove accidental whitespace around column names.
    df.columns = df.columns.str.strip()

    columns = NUM + CAT + [TARGET]

    missing_columns = set(columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            "Training dataset is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    return df[columns].dropna(subset=[TARGET])


def train_model(df: pd.DataFrame) -> Pipeline:
    """Build and train the Ridge regression pipeline.

    Numerical features are imputed using the median and standardized.
    Categorical features are imputed using the most frequent value and
    one-hot encoded, with unknown categories ignored during inference.
    """
    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="median"),
                        ),
                        (
                            "scaler",
                            StandardScaler(),
                        ),
                    ]
                ),
                NUM,
            ),
            (
                "cat",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(
                                strategy="most_frequent"
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore"
                            ),
                        ),
                    ]
                ),
                CAT,
            ),
        ]
    )

    pipe = Pipeline(
        [
            ("preprocess", preprocessor),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )

    pipe.fit(
        df[NUM + CAT],
        df[TARGET],
    )

    return pipe