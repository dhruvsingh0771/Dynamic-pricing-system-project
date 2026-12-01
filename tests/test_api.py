from backend import main
from pathlib import Path
def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_home_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_list_products(client):
    response = client.get("/api/products")

    assert response.status_code == 200

    data = response.json()
    assert data["count"] > 0
    assert len(data["products"]) > 0


def test_get_existing_product(client):
    response = client.get("/api/products/1004793")

    assert response.status_code == 200

    data = response.json()
    assert data["product_id"] == "1004793"
    assert data["latest_historical_price"] > 0


def test_get_nonexistent_product(client):
    response = client.get("/api/products/invalid_product_id")

    assert response.status_code == 404


def test_create_view_event(client):
    payload = {
        "event_type": "view",
        "product_id": "1004793",
        "user_id": "test_user_001",
        "session_id": "test_session_001",
        "price": 448.35,
        "quantity": 1,
    }

    response = client.post("/api/events", json=payload)

    assert response.status_code == 201

    data = response.json()
    assert data["event_type"] == "view"
    assert data["product_id"] == "1004793"
    assert "event_id" in data


def test_create_event_rejects_invalid_type(client):
    payload = {
        "event_type": "invalid_event",
        "product_id": "1004793",
    }

    response = client.post("/api/events", json=payload)

    assert response.status_code == 422


def test_forecast_existing_product(client):
    response = client.get(
        "/api/products/1004793/forecast",
        params={"price": 448.35, "views": 10},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["product_id"] == "1004793"
    assert data["previous_hour_views_used"] == 10
    assert data["traffic_source"] == "query_parameter"
    assert data["predicted_demand"] >= 0


def test_pricing_existing_product(client):
    response = client.get(
        "/api/products/1004793/pricing",
        params={"views": 10},
    )

    assert response.status_code == 200

    data = response.json()
    assert data["product_id"] == "1004793"
    assert data["recommended_price"] > 0
    assert data["predicted_hourly_demand"] >= 0
    assert data["expected_hourly_revenue"] >= 0
    assert len(data["price_candidate_comparison"]) > 0
    assert any(
        candidate["selected"]
        for candidate in data["price_candidate_comparison"]
    )


def test_accept_recommended_price(client):
    pricing_response = client.get(
        "/api/products/1004793/pricing",
        params={"views": 10},
    )

    assert pricing_response.status_code == 200
    recommended_price = pricing_response.json()["recommended_price"]

    accept_response = client.post(
        "/api/products/1004793/accept-price",
        params={"accepted_price": recommended_price},
    )

    assert accept_response.status_code == 200
    assert accept_response.json()["active_price"] == recommended_price


def test_active_price_persists(client):
    # Create a recommendation in this test's isolated database.
    pricing_response = client.get(
        "/api/products/1004793/pricing",
        params={"views": 10},
    )
    assert pricing_response.status_code == 200

    recommended_price = pricing_response.json()["recommended_price"]

    # Accept the recommendation.
    accept_response = client.post(
        "/api/products/1004793/accept-price",
        params={"accepted_price": recommended_price},
    )
    assert accept_response.status_code == 200

    # Verify the accepted price can be retrieved.
    response = client.get("/api/products/1004793/active-price")

    assert response.status_code == 200
    assert response.json()["product_id"] == "1004793"
    assert response.json()["active_price"] == recommended_price

def test_get_nonexistent_product_forecast(client):
    response = client.get("/api/products/invalid_product_id/forecast")

    assert response.status_code == 404


def test_get_nonexistent_product_pricing(client):
    response = client.get("/api/products/invalid_product_id/pricing")

    assert response.status_code == 404


def test_create_event_rejects_missing_required_fields(client):
    payload = {
        "event_type": "view"
    }

    response = client.post("/api/events", json=payload)

    assert response.status_code == 422


def test_create_event_rejects_invalid_json_type(client):
    payload = {
        "event_type": "view",
        "product_id": "1004793",
        "price": "not_a_number"
    }

    response = client.post("/api/events", json=payload)

    assert response.status_code == 422


def test_active_price_for_unknown_product(client):
    response = client.get("/api/products/invalid_product_id/active-price")

    assert response.status_code == 404
    

def test_pricing_response_includes_revenue_improvement(client):
    response = client.get(
        "/api/products/1004793/pricing",
        params={"views": 10},
    )

    assert response.status_code == 200

    data = response.json()

    assert "revenue_improvement_percent" in data
    assert isinstance(data["revenue_improvement_percent"], (int, float))
    assert data["revenue_improvement_percent"] >= 0

    if data["recommended_price"] == data["current_price"]:
        assert data["revenue_improvement_percent"] == 0

def test_pricing_rejects_invalid_hour(client):
    response = client.get(
        "/api/products/1004793/pricing",
        params={
            "views": 10,
            "hour": "not-a-valid-datetime",
        },
    )

    assert response.status_code == 422
def test_pricing_rejects_nan_price(client):
    response = client.get(
        "/api/products/1004793/pricing",
        params={
            "price": "nan",
            "views": 10,
        },
    )

    assert response.status_code == 422
def test_pricing_rejects_infinite_price(client):
    response = client.get(
        "/api/products/1004793/pricing",
        params={
            "price": "inf",
            "views": 10,
        },
    )

    assert response.status_code == 422
def test_pricing_rejects_negative_infinite_price(client):
    response = client.get(
        "/api/products/1004793/pricing",
        params={
            "price": "-inf",
            "views": 10,
        },
    )

    assert response.status_code == 422
def test_pricing_rejects_negative_price(client):
    response = client.get(
        "/api/products/1004793/pricing",
        params={
            "price": -100,
            "views": 10,
        },
    )

    assert response.status_code == 422
def test_pricing_rejects_zero_price(client):
    response = client.get(
        "/api/products/1004793/pricing",
        params={
            "price": 0,
            "views": 10,
        },
    )

    assert response.status_code == 422
def test_pricing_rejects_negative_views(client):
    response = client.get(
        "/api/products/1004793/pricing",
        params={
            "price": 100,
            "views": -10,
        },
    )

    assert response.status_code == 422
def test_pricing_returns_500_when_model_artifact_is_corrupted(
    client, monkeypatch
):
    def mock_joblib_load(path):
        raise Exception("Corrupted model file")

    monkeypatch.setattr(
        "backend.main.joblib.load",
        mock_joblib_load,
    )

    # Clear the cached model so joblib.load() is called again.
    main.load_model_artifact.cache_clear()

    response = client.get(
        "/api/products/1004793/pricing",
        params={"views": 10},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Failed to load the trained demand model."
    )
def test_pricing_returns_500_when_model_artifact_is_missing(
    client, monkeypatch
):
    from pathlib import Path

    missing_model_path = Path("nonexistent_model.joblib")

    monkeypatch.setattr(
        main,
        "MODEL_PATH",
        missing_model_path,
    )

    main.load_model_artifact.cache_clear()

    response = client.get(
        "/api/products/1004793/pricing",
        params={"views": 10},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Trained demand model was not found."
    )