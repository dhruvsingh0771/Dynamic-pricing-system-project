
import numpy as np
import math

MIN_REVENUE_IMPROVEMENT_PERCENT = 1.0


def apply_revenue_improvement_threshold(
    current_price: float,
    current_price_demand: float,
    current_price_revenue: float,
    recommended_price: float,
    predicted_demand: float,
    expected_revenue: float,
    minimum_improvement_percent: float = MIN_REVENUE_IMPROVEMENT_PERCENT,
) -> tuple[float, float, float, float]:
    """
    Apply a minimum revenue improvement threshold.

    If the recommended price does not improve revenue sufficiently,
    retain the current price and its predicted demand/revenue.
    """

    values = {
        "current_price": current_price,
        "current_price_demand": current_price_demand,
        "current_price_revenue": current_price_revenue,
        "recommended_price": recommended_price,
        "predicted_demand": predicted_demand,
        "expected_revenue": expected_revenue,
        "minimum_improvement_percent": minimum_improvement_percent,
    }

    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")

    if current_price <= 0:
        raise ValueError("current_price must be greater than 0")

    if recommended_price <= 0:
        raise ValueError("recommended_price must be greater than 0")

    if current_price_demand < 0:
        raise ValueError("current_price_demand cannot be negative")

    if predicted_demand < 0:
        raise ValueError("predicted_demand cannot be negative")

    if current_price_revenue < 0:
        raise ValueError("current_price_revenue cannot be negative")

    if expected_revenue < 0:
        raise ValueError("expected_revenue cannot be negative")

    if minimum_improvement_percent < 0:
        raise ValueError("minimum_improvement_percent cannot be negative")

    # Calculate revenue improvement percentage
    if current_price_revenue > 0:
        revenue_improvement_percent = (
            (expected_revenue - current_price_revenue)
            / current_price_revenue
            * 100
        )
    else:
        revenue_improvement_percent = 0.0

    # Hold the current price if improvement is insufficient
    if revenue_improvement_percent < minimum_improvement_percent:
        recommended_price = current_price
        predicted_demand = current_price_demand
        expected_revenue = current_price_revenue
        revenue_improvement_percent = 0.0

    return (
        float(recommended_price),
        float(predicted_demand),
        float(expected_revenue),
        float(revenue_improvement_percent),
    )


def generate_price_candidates(
    current_price: float,
    historical_min: float,
    historical_max: float,
    guardrail_min: float,
    guardrail_max: float,
) -> np.ndarray:
    """
    Generate valid candidate prices within historical and guardrail limits.

    Uses a finer 1% price interval to improve optimization precision.
    """

    inputs = {
        "current_price": current_price,
        "historical_min": historical_min,
        "historical_max": historical_max,
        "guardrail_min": guardrail_min,
        "guardrail_max": guardrail_max,
    }

    for name, value in inputs.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")

    if current_price <= 0:
        raise ValueError("current_price must be greater than 0")

    if historical_min < 0 or historical_max < 0:
        raise ValueError("Historical price bounds cannot be negative")

    if historical_min > historical_max:
        raise ValueError("historical_min cannot exceed historical_max")

    if guardrail_min < 0 or guardrail_max < 0:
        raise ValueError("Guardrail price bounds cannot be negative")

    if guardrail_min > guardrail_max:
        raise ValueError("guardrail_min cannot exceed guardrail_max")

    # Calculate the effective allowed price range
    safe_min = max(historical_min, guardrail_min)
    safe_max = min(historical_max, guardrail_max)

    if safe_min > safe_max:
        raise ValueError("No price satisfies all constraints.")

    # Generate candidate prices from 80% to 120% of current price
    # using 1% intervals instead of 5% intervals.
    candidates = current_price * np.arange(0.80, 1.201, 0.01)

    # Filter candidates against effective bounds
    candidates = candidates[
        (candidates >= safe_min)
        & (candidates <= safe_max)
    ]

    # Include current price if it is within the permitted range
    if safe_min <= current_price <= safe_max:
        candidates = np.append(candidates, current_price)

    # Remove duplicates and sort
    candidates = np.unique(np.round(candidates, 2))

    # Fallback if no generated candidates are valid
    if len(candidates) == 0:
        safe_price = min(
            max(current_price, safe_min),
            safe_max,
        )

        candidates = np.array([round(safe_price, 2)], dtype=float)

    return candidates.astype(float)


def select_best_price(
    candidates: np.ndarray,
    predicted_demands: np.ndarray,
) -> tuple[float, float, float]:
    """
    Select the price with the highest predicted revenue.

    Revenue = Price × Predicted Demand
    """

    if (
        len(candidates) == 0
        or len(candidates) != len(predicted_demands)
    ):
        raise ValueError(
            "Candidates and predictions must have equal, non-zero lengths."
        )

    if (
        not np.all(np.isfinite(candidates))
        or not np.all(np.isfinite(predicted_demands))
    ):
        raise ValueError(
            "Candidates and predictions must contain finite values."
        )

    if np.any(candidates <= 0):
        raise ValueError("Prices must be positive.")

    if np.any(predicted_demands < 0):
        raise ValueError("Demand cannot be negative.")

    # Calculate expected revenue for every candidate
    revenues = candidates * predicted_demands

    # Find maximum revenue
    best_index = int(np.argmax(revenues))

    return (
        float(candidates[best_index]),
        float(predicted_demands[best_index]),
        float(revenues[best_index]),
    )


def determine_pricing_status(
    current_price: float,
    recommended_price: float,
    unconstrained_price: float,
    historical_min: float,
    historical_max: float,
    guardrail_min: float,
    guardrail_max: float,
) -> tuple[str, str, bool, bool]:
    """
    Determine why a price recommendation was generated.
    """

    historical_limited = (
        unconstrained_price < historical_min
        or unconstrained_price > historical_max
    )

    guardrail_limited = (
        unconstrained_price < guardrail_min
        or unconstrained_price > guardrail_max
    )

    # Historical price boundary limitation
    if historical_limited:
        return (
            "boundary_limited",
            "The unconstrained optimum lies outside historical price bounds.",
            True,
            guardrail_limited,
        )

    # Rolling price guardrail limitation
    if guardrail_limited:
        return (
            "guardrail_limited",
            "The unconstrained optimum is restricted by the rolling price guardrail.",
            False,
            True,
        )

    # No meaningful price change
    if abs(recommended_price - current_price) < 0.01:
        return (
            "price_held",
            "The recommended price remains unchanged because no meaningful price improvement was identified.",
            False,
            False,
        )

    # Meaningful price change recommended
    return (
        "price_adjusted",
        "The model recommends a price adjustment within the historical and rolling guardrail limits.",
        False,
        False,
    )
