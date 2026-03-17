# Nigeria Fuel Price Prediction System

## Project Overview
This project is a complete end-to-end machine learning system for predicting fuel price in Nigeria (naira per liter) using economic and market-related variables. It is designed for local development in VS Code and includes data cleaning, feature engineering, model training, evaluation, prediction, and a Streamlit web application.

## Project Objective
The main objective is to build a professional machine learning application that predicts:

- `fuel_price_naira_per_liter`

using the following economic and operational features:

- `crude_oil_price_usd`
- `exchange_rate_usd_ngn`
- `inflation_rate`
- `transport_cost_index`
- `depot_price`
- `government_policy_index`
- `import_cost`
- `supply_volume`
- `demand_index`
- `year`
- `month`
- `day`
- `quarter`

## Architecture
The system follows this flow:

User → Frontend → Backend → Data Preprocessing → ML Model → Output

## Folder Structure

```text
nigeria-fuel-price-prediction/
│
├── data/
│   ├── raw/
│   │   └── nigeria_fuel_price_dataset_20000_rows.csv
│   ├── processed/
│   │   └── cleaned_fuel_price_data.csv
│
├── models/
│   ├── best_model.joblib
│   ├── scaler.joblib
│   ├── model_metadata.joblib
│
├── notebooks/
│
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── predict.py
│   └── utils.py
│
├── app/
│   └── app.py
│
├── outputs/
│   ├── plots/
│   └── predictions/
│
├── requirements.txt
├── README.md
└── main.py