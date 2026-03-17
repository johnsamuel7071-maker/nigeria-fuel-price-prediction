import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.utils import ensure_directories, get_plot_path, get_prediction_output_path


def evaluate_regression_model(y_true, y_pred, model_name: str) -> dict:
    """Calculate regression evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2_Score": r2,
    }


def create_evaluation_table(results: list[dict]) -> pd.DataFrame:
    """Create sorted model evaluation table."""
    results_df = pd.DataFrame(results)
    return results_df.sort_values(by=["RMSE", "R2_Score"], ascending=[True, False]).reset_index(drop=True)


def plot_actual_vs_predicted(y_true, y_pred, model_name: str) -> str:
    """Save actual vs predicted plot."""
    ensure_directories()

    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.6)
    min_val = min(float(np.min(y_true)), float(np.min(y_pred)))
    max_val = max(float(np.max(y_true)), float(np.max(y_pred)))
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")
    plt.title(f"Actual vs Predicted - {model_name}")
    plt.xlabel("Actual Fuel Price")
    plt.ylabel("Predicted Fuel Price")
    plt.tight_layout()

    output_path = get_plot_path("actual_vs_predicted.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return str(output_path)


def plot_residuals(y_true, y_pred, model_name: str) -> str:
    """Save residual distribution plot."""
    ensure_directories()

    residuals = y_true - y_pred

    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, bins=40, kde=True)
    plt.title(f"Residual Distribution - {model_name}")
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.tight_layout()

    output_path = get_plot_path("residual_plot.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return str(output_path)


def save_test_predictions(X_test: pd.DataFrame, y_test, y_pred, original_df: pd.DataFrame) -> str:
    """Save prediction results to CSV."""
    ensure_directories()

    prediction_df = X_test.copy()
    prediction_df["actual_fuel_price"] = y_test.values if hasattr(y_test, "values") else y_test
    prediction_df["predicted_fuel_price"] = y_pred
    prediction_df["prediction_error"] = prediction_df["actual_fuel_price"] - prediction_df["predicted_fuel_price"]

    if "date" in original_df.columns:
        prediction_df["date"] = original_df.loc[X_test.index, "date"].values

    ordered_columns = []
    if "date" in prediction_df.columns:
        ordered_columns.append("date")
    ordered_columns.extend(list(X_test.columns))
    ordered_columns.extend(["actual_fuel_price", "predicted_fuel_price", "prediction_error"])

    prediction_df = prediction_df[ordered_columns]

    output_path = get_prediction_output_path("test_predictions.csv")
    prediction_df.to_csv(output_path, index=False)
    return str(output_path)