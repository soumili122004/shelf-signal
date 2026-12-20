"""API tests for the Flask web app (requires a trained model: run `python main.py` first)."""

import pytest

from src import config

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="Train the model with main.py first.")

LOVED_BOOK = {
    "title": "The Golden Garden",
    "category": "Fiction",
    "price": 13.99,
    "helpful_votes": 9,
    "total_votes": 10,
    "review_summary": "A must read",
    "review_text": "I absolutely loved this novel. Engaging from the first page to the last.",
    "description": "From the bestselling, award-winning author.",
}


@pytest.fixture(scope="module")
def client():
    from webapp.app import create_app
    return create_app().test_client()


def test_index_page_renders(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Shelf Signal" in response.data


def test_insights_payload(client):
    data = client.get("/api/insights").get_json()
    for key in ("dataset", "overall", "categories", "helpfulness", "votes_trend", "metrics", "model_comparison"):
        assert key in data
    assert "All" in data["helpfulness"]
    assert len(data["metrics"]["confusion_matrix"]) == 2


def test_predict_loved_book(client):
    result = client.post("/api/predict", json=LOVED_BOOK).get_json()
    assert result["label"] == config.POSITIVE_LABEL
    assert 0 <= result["percentile"] <= 100
    assert result["explanation"]["lifting"]


def test_predict_rejects_invalid_votes(client):
    response = client.post("/api/predict", json={**LOVED_BOOK, "helpful_votes": 5, "total_votes": 2})
    assert response.status_code == 400
    assert "exceed" in response.get_json()["error"]


def test_predict_rejects_non_json(client):
    response = client.post("/api/predict", data="not json", content_type="text/plain")
    assert response.status_code == 400


def test_random_book_is_form_ready(client):
    book = client.get("/api/random-book").get_json()
    assert {"title", "category", "review_text", "helpful_votes", "total_votes"} <= set(book)
