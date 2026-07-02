from pathlib import Path

import pandas as pd


FEATURE_COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
TARGET_COLUMN = "target"
ALL_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]


def load_dataset(csv_path: str | Path = "dataset/heart.csv") -> pd.DataFrame:
    """Load and validate the heart disease dataset."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    missing_columns = [column for column in ALL_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {missing_columns}")

    return data[ALL_COLUMNS]


def clean_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Return a numerical dataset with missing values and duplicates removed."""
    cleaned = data.copy()
    for column in ALL_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna().drop_duplicates()
    cleaned[TARGET_COLUMN] = (cleaned[TARGET_COLUMN] > 0).astype(int)
    return cleaned


def split_features_target(data: pd.DataFrame):
    """Separate feature matrix X and target vector y."""
    return data[FEATURE_COLUMNS], data[TARGET_COLUMN]


def inspect_dataset(data: pd.DataFrame) -> dict:
    """Build a compact inspection summary for reports or debugging."""
    return {
        "shape": data.shape,
        "columns": list(data.columns),
        "missing_values": data.isna().sum().to_dict(),
        "duplicate_rows": int(data.duplicated().sum()),
        "target_counts": data[TARGET_COLUMN].value_counts().sort_index().to_dict(),
    }
