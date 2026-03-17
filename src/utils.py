from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUTPUTS_DIR / "plots"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"


def ensure_directories() -> None:
    """Create all required project directories."""
    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        PLOTS_DIR,
        PREDICTIONS_DIR,
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


def get_raw_dataset_path(filename: str = "nigeria_fuel_price_dataset_20000_rows.csv") -> Path:
    """Return the raw dataset path."""
    return RAW_DATA_DIR / filename


def get_cleaned_dataset_path(filename: str = "cleaned_fuel_price_data.csv") -> Path:
    """Return the cleaned dataset path."""
    return PROCESSED_DATA_DIR / filename


def get_model_path(filename: str) -> Path:
    """Return the model file path."""
    return MODELS_DIR / filename


def get_plot_path(filename: str) -> Path:
    """Return the plot output path."""
    return PLOTS_DIR / filename


def get_prediction_output_path(filename: str = "test_predictions.csv") -> Path:
    """Return the predictions output path."""
    return PREDICTIONS_DIR / filename