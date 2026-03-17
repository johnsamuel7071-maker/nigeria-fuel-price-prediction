import sys
from pathlib import Path
import pandas as pd

# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.utils import ensure_directories, get_cleaned_dataset_path, get_raw_dataset_path


NUMERIC_COLUMNS = [
    "crude_oil_price_usd",
    "exchange_rate_usd_ngn",
    "inflation_rate",
    "transport_cost_index",
    "depot_price",
    "government_policy_index",
    "import_cost",
    "supply_volume",
    "demand_index",
    "fuel_price_naira_per_liter",
]


def load_raw_data(filename: str = "nigeria_fuel_price_dataset_20000_rows.csv") -> pd.DataFrame:
    """Load raw dataset from the data/raw folder."""
    path = get_raw_dataset_path(filename)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            f"Please put the dataset inside: {ROOT_DIR / 'data' / 'raw'}"
        )
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate the dataset."""
    df = df.copy()

    print("Initial dataset shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types before cleaning:")
    print(df.dtypes)

    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    duplicate_count = df.duplicated().sum()
    print(f"\nDuplicate rows found: {duplicate_count}")

    if duplicate_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    if "date" not in df.columns:
        raise ValueError("The dataset must contain a 'date' column.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Missing expected column: {col}")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print("\nMissing values after conversion:")
    print(df.isnull().sum())

    df = df.dropna().reset_index(drop=True)

    print("\nFinal cleaned dataset shape:", df.shape)
    print("\nPreview of cleaned data:")
    print(df.head())

    return df


def save_clean_data(df: pd.DataFrame, filename: str = "cleaned_fuel_price_data.csv") -> str:
    """Save cleaned dataset to the processed folder."""
    ensure_directories()
    output_path = get_cleaned_dataset_path(filename)
    df.to_csv(output_path, index=False)
    return str(output_path)


def run_data_cleaning(filename: str = "nigeria_fuel_price_dataset_20000_rows.csv") -> pd.DataFrame:
    """Run complete data cleaning pipeline."""
    ensure_directories()
    raw_df = load_raw_data(filename)
    cleaned_df = clean_data(raw_df)
    saved_path = save_clean_data(cleaned_df)
    print(f"\nCleaned dataset saved to: {saved_path}")
    return cleaned_df


if __name__ == "__main__":
    run_data_cleaning()