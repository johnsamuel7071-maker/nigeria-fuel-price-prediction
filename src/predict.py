import sys
from pathlib import Path
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.utils import get_model_path


def load_prediction_artifacts():
    """Load saved model artifacts."""
    model = joblib.load(get_model_path("best_model.joblib"))
    scaler = joblib.load(get_model_path("scaler.joblib"))
    metadata = joblib.load(get_model_path("model_metadata.joblib"))
    return model, scaler, metadata


def build_input_dataframe(
    crude_oil_price_usd: float,
    exchange_rate_usd_ngn: float,
    inflation_rate: float,
    transport_cost_index: float,
    depot_price: float,
    government_policy_index: float,
    import_cost: float,
    supply_volume: float,
    demand_index: float,
    year: int,
    month: int,
    day: int,
    quarter: int,
) -> pd.DataFrame:
    """Build input dataframe in the correct feature order."""
    return pd.DataFrame({
        "crude_oil_price_usd": [crude_oil_price_usd],
        "exchange_rate_usd_ngn": [exchange_rate_usd_ngn],
        "inflation_rate": [inflation_rate],
        "transport_cost_index": [transport_cost_index],
        "depot_price": [depot_price],
        "government_policy_index": [government_policy_index],
        "import_cost": [import_cost],
        "supply_volume": [supply_volume],
        "demand_index": [demand_index],
        "year": [year],
        "month": [month],
        "day": [day],
        "quarter": [quarter],
    })


def predict_fuel_price(input_df: pd.DataFrame) -> float:
    """Predict fuel price from input features."""
    model, scaler, metadata = load_prediction_artifacts()

    feature_columns = metadata["feature_columns"]
    best_model_name = metadata["best_model_name"]
    scaled_model_names = metadata.get("scaled_model_names", [])

    input_df = input_df[feature_columns]

    if best_model_name in scaled_model_names:
        processed_input = scaler.transform(input_df)
    else:
        processed_input = input_df

    prediction = model.predict(processed_input)[0]
    return float(prediction)


if __name__ == "__main__":
    sample = build_input_dataframe(
        crude_oil_price_usd=85.0,
        exchange_rate_usd_ngn=1500.0,
        inflation_rate=30.0,
        transport_cost_index=1.5,
        depot_price=700.0,
        government_policy_index=0.7,
        import_cost=750.0,
        supply_volume=5000.0,
        demand_index=1.0,
        year=2026,
        month=3,
        day=16,
        quarter=1,
    )
    print(f"Predicted fuel price: ₦{predict_fuel_price(sample):,.2f}")