import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.data_cleaning import run_data_cleaning
from src.evaluate_model import (
    create_evaluation_table,
    evaluate_regression_model,
    plot_actual_vs_predicted,
    plot_residuals,
    save_test_predictions,
)
from src.feature_engineering import FEATURE_COLUMNS, prepare_features_and_target
from src.utils import ensure_directories, get_model_path


RANDOM_STATE = 42
SCALED_MODEL_NAMES = ["Linear Regression"]


def get_models() -> dict:
    """Return machine learning regression models."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
    }


def train_models(X_train, y_train, X_test, scaler) -> tuple[dict, dict]:
    """Train all models and return trained models and predictions."""
    models = get_models()
    trained_models = {}
    predictions = {}

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    for model_name, model in models.items():
        if model_name in SCALED_MODEL_NAMES:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        trained_models[model_name] = model
        predictions[model_name] = y_pred

    return trained_models, predictions


def save_artifacts(best_model, scaler, feature_columns, best_model_name: str) -> None:
    """Save trained model, scaler, and metadata."""
    ensure_directories()

    joblib.dump(best_model, get_model_path("best_model.joblib"))
    joblib.dump(scaler, get_model_path("scaler.joblib"))
    joblib.dump(
        {
            "best_model_name": best_model_name,
            "feature_columns": feature_columns,
            "scaled_model_names": SCALED_MODEL_NAMES,
        },
        get_model_path("model_metadata.joblib"),
    )


def run_training_pipeline(dataset_filename: str = "nigeria_fuel_price_dataset_20000_rows.csv") -> dict:
    """Run the complete training pipeline."""
    ensure_directories()

    cleaned_df = run_data_cleaning(dataset_filename)
    X, y, processed_df = prepare_features_and_target(cleaned_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        shuffle=False,
    )

    scaler = StandardScaler()
    trained_models, predictions = train_models(X_train, y_train, X_test, scaler)

    evaluation_results = []
    for model_name, y_pred in predictions.items():
        metrics = evaluate_regression_model(y_test, y_pred, model_name)
        evaluation_results.append(metrics)

    evaluation_df = create_evaluation_table(evaluation_results)
    best_model_name = evaluation_df.loc[0, "Model"]
    best_model = trained_models[best_model_name]
    best_predictions = predictions[best_model_name]

    save_artifacts(best_model, scaler, FEATURE_COLUMNS, best_model_name)

    actual_plot_path = plot_actual_vs_predicted(y_test, best_predictions, best_model_name)
    residual_plot_path = plot_residuals(y_test, best_predictions, best_model_name)
    predictions_path = save_test_predictions(X_test, y_test, best_predictions, processed_df)

    print("\nModel Performance:")
    print(evaluation_df)
    print(f"\nBest model: {best_model_name}")
    print(f"Actual vs Predicted plot saved to: {actual_plot_path}")
    print(f"Residual plot saved to: {residual_plot_path}")
    print(f"Predictions saved to: {predictions_path}")

    if hasattr(best_model, "feature_importances_"):
        feature_importance_df = pd.DataFrame({
            "Feature": FEATURE_COLUMNS,
            "Importance": best_model.feature_importances_,
        }).sort_values(by="Importance", ascending=False)

        print("\nFeature Importance:")
        print(feature_importance_df)

    return {
        "evaluation_table": evaluation_df,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "scaler": scaler,
        "X_test": X_test,
        "y_test": y_test,
        "predictions": best_predictions,
        "processed_df": processed_df,
    }


if __name__ == "__main__":
    run_training_pipeline()