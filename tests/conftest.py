
import pytest
from fastapi.testclient import TestClient

from backend import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Give each test its own temporary SQLite database.
    test_db = tmp_path / "test_events.db"
    monkeypatch.setattr(main, "DATABASE_PATH", test_db)

    # Initialize the temporary database through the app lifecycle.
    with TestClient(main.app) as test_client:
        yield test_client
