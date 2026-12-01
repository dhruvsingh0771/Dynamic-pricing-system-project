
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import OneHotEncoder

DATA_FILE = Path("data/processed/final_hourly_15_products.csv")
OUTPUT_FILE = Path("data/processed/validated_price_boundaries.csv")

df = pd.read_csv(DATA_FILE)
df["hour"] = pd.to_datetime(df["hour"], utc=True)
df = df.sort_values(["hour", "product_id"]).reset_index(drop=True)

df["log_price"] = np.log(df["price"].clip(lower=0.01))
df["log_previous_hour_views"] = np.log1p(
    df["previous_hour_views"].clip(lower=0)
)
df["hour_of_day"] = df["hour"].dt.hour
df["day_of_week"] = df["hour"].dt.dayofweek

df = df.dropna(
    subset=[
        "hour",
        "product_id",
        "price",
        "previous_hour_views",
        "purchases",
    ]
).copy()

# ---------------------------------------------------------
# Chronological 80:20 split by unique hours
# ---------------------------------------------------------
hours = np.sort(df["hour"].unique())
cutoff = int(len(hours) * 0.80)
train_hours = set(hours[:cutoff])

train = df[df["hour"].isin(train_hours)].copy()
latest = (
    df.sort_values("hour")
    .groupby("product_id")
    .tail(1)
    .copy()
)

encoder = OneHotEncoder(handle_unknown="ignore")
train_dummies = encoder.fit_transform(
    train[["product_id"]]
).toarray()

product_ids = [str(x) for x in encoder.categories_[0]]
product_index = {pid: i for i, pid in enumerate(product_ids)}
n_products = len(product_ids)

def build_features(frame):
    log_price = np.log(frame["price"].to_numpy(dtype=float))
    log_views = np.log1p(
        frame["previous_hour_views"].to_numpy(dtype=float)
    )
    hour_of_day = frame["hour"].dt.hour.to_numpy()
    day_of_week = frame["hour"].dt.dayofweek.to_numpy()

    dummies = encoder.transform(
        frame[["product_id"]]
    ).toarray()

    interactions = dummies * log_price[:, None]

    return np.column_stack([
        log_price,
        log_views,
        hour_of_day,
        day_of_week,
        dummies,
        interactions,
    ])

X_train = build_features(train)
y_train = train["purchases"].to_numpy(dtype=float)

model = PoissonRegressor(alpha=0.001, max_iter=2000)
model.fit(X_train, y_train)

# ---------------------------------------------------------
# Evaluate each product using its latest observed context.
# Use training-period price bounds consistently.
# ---------------------------------------------------------
results = []

for _, context in latest.iterrows():
    pid = str(context["product_id"])

    if pid not in product_index:
        continue

    history = train[train["product_id"].astype(str) == pid]

    if history.empty:
        continue

    min_price = float(history["price"].min())
    max_price = float(history["price"].max())
    context_price = float(context["price"])

    candidates = np.linspace(min_price, max_price, 101)

    candidate_frame = pd.DataFrame({
        "product_id": [context["product_id"]] * len(candidates),
        "price": candidates,
        "previous_hour_views": [
            max(float(context["previous_hour_views"]), 0)
        ] * len(candidates),
        "hour": [context["hour"]] * len(candidates),
    })

    X_candidates = build_features(candidate_frame)
    demand = np.clip(model.predict(X_candidates), 0, None)
    revenue = candidates * demand

    best = int(np.argmax(revenue))
    best_price = float(candidates[best])

    if best == 0:
        boundary = "minimum"
    elif best == len(candidates) - 1:
        boundary = "maximum"
    else:
        boundary = "interior"

    # Compare latest observed price with the training range.
    if context_price < min_price:
        context_status = "below training range"
    elif context_price > max_price:
        context_status = "above training range"
    else:
        context_status = "inside training range"

    results.append({
        "product_id": pid,
        "context_time": context["hour"],
        "context_price": context_price,
        "context_price_status": context_status,
        "training_min_price": min_price,
        "training_max_price": max_price,
        "recommended_candidate": best_price,
        "recommended_boundary": boundary,
        "estimated_revenue_at_min": float(revenue[0]),
        "estimated_revenue_at_best": float(revenue[best]),
        "estimated_revenue_at_max": float(revenue[-1]),
        "revenue_gain_vs_min_pct": (
            (revenue[best] / revenue[0] - 1) * 100
            if revenue[0] > 0 else np.nan
        ),
        "revenue_gain_vs_max_pct": (
            (revenue[best] / revenue[-1] - 1) * 100
            if revenue[-1] > 0 else np.nan
        ),
    })

result = pd.DataFrame(results).sort_values("product_id")
result.to_csv(OUTPUT_FILE, index=False)

print("========== PRICE BOUNDARY VALIDATION ==========")
print(f"Training hours: {len(train_hours)} of {len(hours)}")
print(f"Products evaluated: {len(result)}")
print("\nContext price status:")
print(result["context_price_status"].value_counts().to_string())

print("\nRecommended price locations:")
print(result["recommended_boundary"].value_counts().to_string())

columns = [
    "product_id",
    "context_price_status",
    "training_min_price",
    "training_max_price",
    "recommended_candidate",
    "recommended_boundary",
    "revenue_gain_vs_min_pct",
    "revenue_gain_vs_max_pct",
]

print("\nProduct-level results:")
print(result[columns].round(3).to_string(index=False))
print(f"\nSaved to: {OUTPUT_FILE}")

print(
    "\nReminder: estimated revenue is price × predicted demand, "
    "not profit or verified real-world revenue. This experiment "
    "does not alter production pricing."
)
