
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data/processed/final_hourly_15_products.csv"
MODEL_FILE = ROOT / "models/demand_model_lagged.joblib"
OUTPUT_FILE = ROOT / "data/processed/price_sensitivity_stress_results.csv"

GUARDRAIL = 0.05
CANDIDATE_COUNT = 101

# Scale the price-related terms:
# 0.5 = flatter, 1.0 = baseline, 1.5 = steeper.
SCENARIOS = {
    "flatter_50pct": 0.5,
    "baseline": 1.0,
    "steeper_150pct": 1.5,
}

df = pd.read_csv(DATA_FILE)
df["hour"] = pd.to_datetime(df["hour"], utc=True)
df["product_id"] = df["product_id"].astype(str)
df = df.sort_values(["hour", "product_id"]).reset_index(drop=True)

df["log_price"] = np.log(df["price"].clip(lower=0.01))
df["log_previous_hour_views"] = np.log1p(
    df["previous_hour_views"].clip(lower=0)
)
df["hour_sin"] = np.sin(2 * np.pi * df["hour"].dt.hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"].dt.hour / 24)
df["day_of_week"] = df["hour"].dt.dayofweek

df = df.dropna(
    subset=[
        "hour",
        "product_id",
        "price",
        "previous_hour_views",
    ]
).copy()

artifact = joblib.load(MODEL_FILE)
model = artifact["model"]
feature_columns = list(artifact["feature_columns"])

products = sorted(df["product_id"].unique())
dummy_products = products[1:]


def make_matrix(frame):
    X = pd.DataFrame(index=frame.index)

    X["log_price"] = frame["log_price"].astype(float)
    X["log_previous_hour_views"] = (
        frame["log_previous_hour_views"].astype(float)
    )
    X["hour_sin"] = frame["hour_sin"].astype(float)
    X["hour_cos"] = frame["hour_cos"].astype(float)
    X["day_of_week"] = frame["day_of_week"].astype(float)

    for product in dummy_products:
        name = f"product_{product}"
        X[name] = (frame["product_id"] == product).astype(float)
        X[f"{name}_x_log_price"] = (
            X[name] * frame["log_price"]
        )

    return X.reindex(columns=feature_columns, fill_value=0.0)


def scale_price_response(X, factor):
    """Scale log-price and product-specific price interactions."""
    X_scaled = X.copy()

    price_columns = ["log_price"] + [
        column
        for column in feature_columns
        if column.endswith("_x_log_price")
    ]

    X_scaled.loc[:, price_columns] *= factor

    return X_scaled


latest = (
    df.sort_values("hour")
    .groupby("product_id", as_index=False)
    .tail(1)
    .sort_values("product_id")
)

results = []

for _, context in latest.iterrows():
    product = context["product_id"]
    history = df[df["product_id"] == product]

    current_price = float(context["price"])
    historical_min = float(history["price"].min())
    historical_max = float(history["price"].max())

    lower = max(
        historical_min,
        current_price * (1 - GUARDRAIL)
    )
    upper = min(
        historical_max,
        current_price * (1 + GUARDRAIL)
    )

    candidates = np.linspace(
        lower,
        upper,
        CANDIDATE_COUNT
    )

    candidate_frame = pd.DataFrame({
        "product_id": [product] * len(candidates),
        "price": candidates,
        "log_price": np.log(candidates),
        "log_previous_hour_views": [
            np.log1p(
                max(float(context["previous_hour_views"]), 0)
            )
        ] * len(candidates),
        "hour_sin": [float(context["hour_sin"])] * len(candidates),
        "hour_cos": [float(context["hour_cos"])] * len(candidates),
        "day_of_week": [
            float(context["day_of_week"])
        ] * len(candidates),
    })

    X = make_matrix(candidate_frame)

    for scenario, factor in SCENARIOS.items():
        X_scenario = scale_price_response(X, factor)

        predicted_demand = np.clip(
            model.predict(X_scenario),
            0,
            None
        )

        estimated_revenue = candidates * predicted_demand
        best_index = int(np.argmax(estimated_revenue))

        results.append({
            "product_id": product,
            "scenario": scenario,
            "price_response_factor": factor,
            "current_price": current_price,
            "guardrail_min": lower,
            "guardrail_max": upper,
            "recommended_price": float(candidates[best_index]),
            "estimated_demand": float(
                predicted_demand[best_index]
            ),
            "estimated_revenue": float(
                estimated_revenue[best_index]
            ),
        })

result = pd.DataFrame(results)
result.to_csv(OUTPUT_FILE, index=False)

print("========== PRICE-SENSITIVITY STRESS TEST ==========")
print(f"Products tested: {latest['product_id'].nunique()}")
print(f"Scenarios: {len(SCENARIOS)}")
print(f"Candidates per product: {CANDIDATE_COUNT}")

print("\nRecommended prices by scenario:")
print(
    result.pivot(
        index="product_id",
        columns="scenario",
        values="recommended_price"
    ).round(2).to_string()
)

print("\nScenario summary:")
print(
    result.groupby("scenario").agg(
        mean_recommended_price=("recommended_price", "mean"),
        mean_estimated_revenue=("estimated_revenue", "mean"),
        minimum_recommendations=(
            "recommended_price",
            lambda s: 0
        ),
    ).round(4).to_string()
)

print(f"\nSaved results to: {OUTPUT_FILE}")
print("Production model and API were not modified.")
print(
    "Important: this is a coefficient stress scenario, "
    "not a retrained or validated demand model."
)
