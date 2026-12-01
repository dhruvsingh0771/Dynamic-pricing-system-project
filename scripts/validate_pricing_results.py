
import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

TRAIN_PATH = "data/processed/train_demand.csv"
RESULTS_PATH = "data/processed/pricing_simulation_results.csv"

train = pd.read_csv(TRAIN_PATH)
results = pd.read_csv(RESULTS_PATH)

train["product_id"] = train["product_id"].astype(str)
results["product_id"] = results["product_id"].astype(str)

train["hour"] = pd.to_datetime(train["hour"], utc=True)
results["hour"] = pd.to_datetime(results["hour"], utc=True)

results = results.sort_values(
    ["product_id", "hour"]
).reset_index(drop=True)

# --------------------------------------------------
# 2. Training price ranges
# --------------------------------------------------

price_ranges = train.groupby("product_id")["price"].agg(
    training_min_price="min",
    training_max_price="max"
)

# --------------------------------------------------
# 3. Product-level revenue and price summary
# --------------------------------------------------

summary = results.groupby("product_id").agg(
    records=("hour", "count"),
    baseline_revenue=("baseline_expected_revenue", "sum"),
    optimized_revenue=("optimized_expected_revenue", "sum"),
    average_historical_price=("price", "mean"),
    average_optimized_price=("optimized_price", "mean"),
).join(price_ranges)

summary["revenue_difference"] = (
    summary["optimized_revenue"]
    - summary["baseline_revenue"]
)

summary["revenue_difference_pct"] = np.where(
    summary["baseline_revenue"] != 0,
    summary["revenue_difference"]
    / summary["baseline_revenue"] * 100,
    np.nan
)

summary["average_price_change_pct"] = (
    summary["average_optimized_price"]
    / summary["average_historical_price"] - 1
) * 100

# --------------------------------------------------
# 4. Check training price bounds
# --------------------------------------------------

results = results.join(
    price_ranges,
    on="product_id"
)

results["outside_training_price_range"] = (
    (results["optimized_price"] < results["training_min_price"])
    | (results["optimized_price"] > results["training_max_price"])
)

outside_range_count = int(
    results["outside_training_price_range"].sum()
)

# --------------------------------------------------
# 5. Check consecutive-hour 5% guardrail
# --------------------------------------------------

results["previous_price"] = (
    results.groupby("product_id")["optimized_price"].shift(1)
)

results["previous_hour"] = (
    results.groupby("product_id")["hour"].shift(1)
)

results["elapsed_hours"] = (
    results["hour"] - results["previous_hour"]
).dt.total_seconds() / 3600

results["sequential_change_pct"] = (
    results["optimized_price"] / results["previous_price"] - 1
) * 100

consecutive = results[
    (results["elapsed_hours"] == 1)
    & results["sequential_change_pct"].notna()
]

violations = consecutive[
    consecutive["sequential_change_pct"].abs() > 5.000001
]

# --------------------------------------------------
# 6. Display results
# --------------------------------------------------

summary = summary.sort_values(
    "revenue_difference_pct",
    ascending=False
)

print("\n========== PRODUCT-LEVEL REVENUE ==========")
print(summary.round(2).to_string())

print("\n========== VALIDATION CHECKS ==========")
print(f"Products evaluated: {len(summary)}")
print(f"Records evaluated: {len(results)}")
print(f"Prices outside training ranges: {outside_range_count}")
print(f"Consecutive-hour transitions checked: {len(consecutive)}")
print(f"5% guardrail violations: {len(violations)}")

print("\n========== BEST AND WORST PRODUCTS ==========")

if not summary.empty:
    best = summary.iloc[0]
    worst = summary.iloc[-1]

    print(
        f"Highest revenue difference: Product {summary.index[0]} "
        f"({best['revenue_difference_pct']:.2f}%)"
    )

    print(
        f"Lowest revenue difference: Product {summary.index[-1]} "
        f"({worst['revenue_difference_pct']:.2f}%)"
    )

OUTPUT_PATH = "data/processed/product_pricing_validation.csv"
summary.to_csv(OUTPUT_PATH)

print(f"\nProduct summary saved to: {OUTPUT_PATH}")
