
import numpy as np
import pytest
import math

from backend.pricing_logic import (
    generate_price_candidates,
    select_best_price,
    determine_pricing_status,
    apply_revenue_improvement_threshold,
)


def test_candidates_stay_within_all_price_limits():
    candidates = generate_price_candidates(
        current_price=113.26,
        historical_min=100.36,
        historical_max=113.77,
        guardrail_min=107.597,
        guardrail_max=118.923,
    )

    assert len(candidates) > 0
    assert np.all(candidates >= 100.36)
    assert np.all(candidates <= 113.77)
    assert np.all(candidates >= 107.597)
    assert np.all(candidates <= 118.923)


def test_fallback_price_respects_constraints():
    candidates = generate_price_candidates(
        current_price=150.0,
        historical_min=100.0,
        historical_max=120.0,
        guardrail_min=110.0,
        guardrail_max=115.0,
    )

    assert len(candidates) == 1
    assert 110.0 <= candidates[0] <= 115.0


def test_raises_when_constraints_do_not_overlap():
    with pytest.raises(ValueError):
        generate_price_candidates(
            current_price=100.0,
            historical_min=80.0,
            historical_max=90.0,
            guardrail_min=95.0,
            guardrail_max=105.0,
        )


def test_selects_candidate_with_highest_revenue():
    candidates = np.array([100.0, 110.0, 120.0])
    demands = np.array([1.2, 1.1, 0.8])

    price, demand, revenue = select_best_price(candidates, demands)

    assert price == 110.0
    assert demand == 1.1
    assert revenue == pytest.approx(121.0)


def test_rejects_negative_predicted_demand():
    with pytest.raises(ValueError):
        select_best_price(
            np.array([100.0, 110.0]),
            np.array([1.0, -0.1]),
        )


def test_status_is_boundary_limited():
    result = determine_pricing_status(
        current_price=100.0,
        recommended_price=100.0,
        unconstrained_price=130.0,
        historical_min=80.0,
        historical_max=120.0,
        guardrail_min=95.0,
        guardrail_max=105.0,
    )

    assert result == (
        "boundary_limited",
        "The unconstrained optimum lies outside historical price bounds.",
        True,
        True,
    )


def test_status_is_guardrail_limited():
    result = determine_pricing_status(
        current_price=100.0,
        recommended_price=100.0,
        unconstrained_price=110.0,
        historical_min=80.0,
        historical_max=120.0,
        guardrail_min=95.0,
        guardrail_max=105.0,
    )

    assert result == (
        "guardrail_limited",
        "The unconstrained optimum is restricted by the rolling price guardrail.",
        False,
        True,
    )


def test_status_is_price_held():
    result = determine_pricing_status(
        current_price=100.0,
        recommended_price=100.0,
        unconstrained_price=102.0,
        historical_min=80.0,
        historical_max=120.0,
        guardrail_min=95.0,
        guardrail_max=105.0,
    )

    assert result == (
        "price_held",
        "The recommended price remains unchanged because no meaningful price improvement was identified.",
        False,
        False,
    )


def test_status_is_price_adjusted():
    result = determine_pricing_status(
        current_price=100.0,
        recommended_price=103.0,
        unconstrained_price=103.0,
        historical_min=80.0,
        historical_max=120.0,
        guardrail_min=95.0,
        guardrail_max=105.0,
    )

    assert result == (
        "price_adjusted",
        "The model recommends a price adjustment within the historical and rolling guardrail limits.",
        False,
        False,
    )


def test_revenue_threshold_holds_price_below_one_percent():
    result = apply_revenue_improvement_threshold(
        current_price=100.0,
        current_price_demand=10.0,
        current_price_revenue=1000.0,
        recommended_price=100.5,
        predicted_demand=9.95,
        expected_revenue=1005.0,
    )

    assert result == (100.0, 10.0, 1000.0, 0.0)


def test_revenue_threshold_accepts_improvement_at_one_percent():
    result = apply_revenue_improvement_threshold(
        current_price=100.0,
        current_price_demand=10.0,
        current_price_revenue=1000.0,
        recommended_price=102.0,
        predicted_demand=10.0,
        expected_revenue=1010.0,
    )

    assert result == (102.0, 10.0, 1010.0, 1.0)

def test_revenue_threshold_handles_zero_current_revenue():
    result = apply_revenue_improvement_threshold(
        current_price=100.0,
        current_price_demand=0.0,
        current_price_revenue=0.0,
        recommended_price=110.0,
        predicted_demand=1.0,
        expected_revenue=110.0,
    )

    assert result == (100.0, 0.0, 0.0, 0.0)
def test_revenue_threshold_rejects_negative_current_price():
    with pytest.raises(ValueError, match="current_price must be greater than 0"):
        apply_revenue_improvement_threshold(
            current_price=-100.0,
            current_price_demand=10.0,
            current_price_revenue=1000.0,
            recommended_price=110.0,
            predicted_demand=9.0,
            expected_revenue=990.0,
        )
def test_revenue_threshold_rejects_negative_demand():
    with pytest.raises(
        ValueError,
        match="current_price_demand cannot be negative"
    ):
        apply_revenue_improvement_threshold(
            current_price=100.0,
            current_price_demand=-5.0,
            current_price_revenue=1000.0,
            recommended_price=110.0,
            predicted_demand=9.0,
            expected_revenue=990.0,
        )
def test_revenue_threshold_rejects_negative_current_revenue():
    with pytest.raises(
        ValueError,
        match="current_price_revenue cannot be negative"
    ):
        apply_revenue_improvement_threshold(
            current_price=100.0,
            current_price_demand=10.0,
            current_price_revenue=-1000.0,
            recommended_price=110.0,
            predicted_demand=9.0,
            expected_revenue=990.0,
        )
def test_revenue_threshold_rejects_negative_improvement_threshold():
    with pytest.raises(
        ValueError,
        match="minimum_improvement_percent cannot be negative"
    ):
        apply_revenue_improvement_threshold(
            current_price=100.0,
            current_price_demand=10.0,
            current_price_revenue=1000.0,
            recommended_price=110.0,
            predicted_demand=9.0,
            expected_revenue=1100.0,
            minimum_improvement_percent=-1.0,
        )
def test_revenue_threshold_rejects_negative_predicted_demand():
    with pytest.raises(
        ValueError,
        match="predicted_demand cannot be negative"
    ):
        apply_revenue_improvement_threshold(
            current_price=100.0,
            current_price_demand=10.0,
            current_price_revenue=1000.0,
            recommended_price=110.0,
            predicted_demand=-5.0,
            expected_revenue=1100.0,
        )
def test_revenue_threshold_rejects_negative_expected_revenue():
    with pytest.raises(
        ValueError,
        match="expected_revenue cannot be negative"
    ):
        apply_revenue_improvement_threshold(
            current_price=100.0,
            current_price_demand=10.0,
            current_price_revenue=1000.0,
            recommended_price=110.0,
            predicted_demand=9.0,
            expected_revenue=-100.0,
        )
def test_revenue_threshold_rejects_nan_current_price():
    with pytest.raises(
        ValueError,
        match="current_price must be a finite number"
    ):
        apply_revenue_improvement_threshold(
            current_price=math.nan,
            current_price_demand=10.0,
            current_price_revenue=1000.0,
            recommended_price=110.0,
            predicted_demand=9.0,
            expected_revenue=1100.0,
        )
def test_revenue_threshold_rejects_infinite_current_price():
    with pytest.raises(
        ValueError,
        match="current_price must be a finite number"
    ):
        apply_revenue_improvement_threshold(
            current_price=math.inf,
            current_price_demand=10.0,
            current_price_revenue=1000.0,
            recommended_price=110.0,
            predicted_demand=9.0,
            expected_revenue=1100.0,
        )
def test_revenue_threshold_rejects_negative_infinite_current_price():
    with pytest.raises(
        ValueError,
        match="current_price must be a finite number"
    ):
        apply_revenue_improvement_threshold(
            current_price=-math.inf,
            current_price_demand=10.0,
            current_price_revenue=1000.0,
            recommended_price=110.0,
            predicted_demand=9.0,
            expected_revenue=1100.0,
        )

def test_rejects_negative_current_price():
    with pytest.raises(ValueError):
        generate_price_candidates(
            current_price=-100.0,
            historical_min=80.0,
            historical_max=120.0,
            guardrail_min=90.0,
            guardrail_max=110.0,
        )
def test_rejects_reversed_historical_price_bounds():
    with pytest.raises(
        ValueError,
        match="historical_min cannot exceed historical_max",
    ):
        generate_price_candidates(
            current_price=100.0,
            historical_min=120.0,
            historical_max=80.0,
            guardrail_min=90.0,
            guardrail_max=110.0,
        )
def test_rejects_reversed_guardrail_bounds():
    with pytest.raises(
        ValueError,
        match="guardrail_min cannot exceed guardrail_max",
    ):
        generate_price_candidates(
            current_price=100.0,
            historical_min=80.0,
            historical_max=120.0,
            guardrail_min=110.0,
            guardrail_max=90.0,
        )


