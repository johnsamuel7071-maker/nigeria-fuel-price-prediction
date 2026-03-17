import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.predict import build_input_dataframe, predict_fuel_price
from src.utils import get_cleaned_dataset_path, get_model_path


st.set_page_config(page_title="Nigeria Fuel Price Prediction", layout="wide")


def model_available() -> bool:
    """Check whether model files exist."""
    return (
        get_model_path("best_model.joblib").exists()
        and get_model_path("scaler.joblib").exists()
        and get_model_path("model_metadata.joblib").exists()
    )


st.title("Nigeria Fuel Price Prediction System")
st.markdown(
    """
    This application predicts **fuel price in Nigeria (₦ per liter)** using
    economic and market indicators and a trained machine learning model.
    """
)

st.sidebar.header("Project Info")
st.sidebar.write("Architecture:")
st.sidebar.write("User → Frontend → Backend → Data Preprocessing → ML Model → Output")
st.sidebar.write("Frontend: Streamlit")
st.sidebar.write("Backend/ML: Python + Scikit-learn")

if not model_available():
    st.warning("Model files not found. Run `python main.py` first.")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    crude_oil_price_usd = st.number_input("Crude Oil Price (USD)", min_value=0.0, value=85.0, step=0.1)
    exchange_rate_usd_ngn = st.number_input("Exchange Rate (USD/NGN)", min_value=0.0, value=1500.0, step=1.0)
    inflation_rate = st.number_input("Inflation Rate (%)", min_value=0.0, value=30.0, step=0.1)
    transport_cost_index = st.number_input("Transport Cost Index", min_value=0.0, value=1.5, step=0.01)
    depot_price = st.number_input("Depot Price (₦)", min_value=0.0, value=700.0, step=1.0)
    government_policy_index = st.number_input("Government Policy Index", min_value=0.0, max_value=1.0, value=0.7, step=0.01)
    import_cost = st.number_input("Import Cost (₦)", min_value=0.0, value=750.0, step=1.0)

with col2:
    supply_volume = st.number_input("Supply Volume", min_value=0.0, value=5000.0, step=1.0)
    demand_index = st.number_input("Demand Index", min_value=0.0, value=1.0, step=0.01)
    year = st.number_input("Year", min_value=2000, value=2026, step=1)
    month = st.number_input("Month", min_value=1, max_value=12, value=3, step=1)
    day = st.number_input("Day", min_value=1, max_value=31, value=16, step=1)
    quarter = st.number_input("Quarter", min_value=1, max_value=4, value=1, step=1)

if st.button("Predict Fuel Price", use_container_width=True):
    input_df = build_input_dataframe(
        crude_oil_price_usd=crude_oil_price_usd,
        exchange_rate_usd_ngn=exchange_rate_usd_ngn,
        inflation_rate=inflation_rate,
        transport_cost_index=transport_cost_index,
        depot_price=depot_price,
        government_policy_index=government_policy_index,
        import_cost=import_cost,
        supply_volume=supply_volume,
        demand_index=demand_index,
        year=int(year),
        month=int(month),
        day=int(day),
        quarter=int(quarter),
    )

    prediction = predict_fuel_price(input_df)
    st.success(f"Predicted Fuel Price: ₦{prediction:,.2f} per liter")

    with st.expander("Prediction input data"):
        st.dataframe(input_df)

st.markdown("---")
st.subheader("Dataset Preview")

cleaned_path = get_cleaned_dataset_path("cleaned_fuel_price_data.csv")
if cleaned_path.exists():
    preview_df = pd.read_csv(cleaned_path)
    st.dataframe(preview_df.head(10), use_container_width=True)

    st.subheader("Fuel Price Trend Preview")
    st.line_chart(preview_df["fuel_price_naira_per_liter"].head(200))
else:
    st.info("Run the training pipeline first to generate cleaned data preview.")