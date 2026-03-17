import pandas as pd

TARGET_COLUMN = "fuel_price_naira_per_liter"

FEATURE_COLUMNS = [
    "crude_oil_price_usd",
    "exchange_rate_usd_ngn",
    "inflation_rate",
    "transport_cost_index",
    "depot_price",
    "government_policy_index",
    "import_cost",
    "supply_volume",
    "demand_index",
    "year",
    "month",
    "day",
    "quarter",
]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create date-based features from the date column."""
    df = df.copy()

    if "date" not in df.columns:
        raise ValueError("Input dataframe must contain a 'date' column.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["quarter"] = df["date"].dt.quarter

    return df


def prepare_features_and_target(df: pd.DataFrame):
    """Prepare feature matrix, target vector, and processed dataframe."""
    df = add_time_features(df)
    df = df.sort_values("date").reset_index(drop=True)

    expected_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    return X, y, dfimport pandas as pd

TARGET_COLUMN = "fuel_price_naira_per_liter"

FEATURE_COLUMNS = [
    "crude_oil_price_usd",
    "exchange_rate_usd_ngn",
    "inflation_rate",
    "transport_cost_index",
    "depot_price",
    "government_policy_index",
    "import_cost",
    "supply_volume",
    "demand_index",
    "year",
    "month",
    "day",
    "quarter",
]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create date-based features from the date column."""
    df = df.copy()

    if "date" not in df.columns:
        raise ValueError("Input dataframe must contain a 'date' column.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["quarter"] = df["date"].dt.quarter

    return df


def prepare_features_and_target(df: pd.DataFrame):
    """Prepare feature matrix, target vector, and processed dataframe."""
    df = add_time_features(df)
    df = df.sort_values("date").reset_index(drop=True)

    expected_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    return X, y, df