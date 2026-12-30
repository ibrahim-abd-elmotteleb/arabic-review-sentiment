import numpy as np
import pytest

import app
from classifier import MODEL, WEIGHTS

REVIEW = {"review": "الخدمة ممتازة"}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app.subjectivity, "is_fact", lambda text: False)
    monkeypatch.setattr(app.embedding, "embed", lambda text: WEIGHTS)
    return app.app.test_client()


def test_positive_review(client):
    assert client.post("/predict", json=REVIEW).get_json() == {"prediction": app.POSITIVE}


def test_negative_review(client, monkeypatch):
    monkeypatch.setattr(app.embedding, "embed", lambda text: -WEIGHTS)
    assert client.post("/predict", json=REVIEW).get_json() == {"prediction": app.NEGATIVE}


def test_a_fact_is_not_classified(client, monkeypatch):
    monkeypatch.setattr(app.subjectivity, "is_fact", lambda text: True)
    assert client.post("/predict", json=REVIEW).get_json() == {"prediction": app.NOT_AN_OPINION}


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        {},
        {"review": "  "},
        {"review": 5},
        {"review": "good"},
        {"review": "ا" * 5001},
    ],
)
def test_invalid_reviews_are_refused(client, body):
    assert client.post("/predict", json=body).status_code == 400


def test_errors_do_not_show_details(client, monkeypatch):
    def fail(text):
        raise RuntimeError("private detail")

    monkeypatch.setattr(app.embedding, "embed", fail)
    response = client.post("/predict", json=REVIEW)
    assert response.status_code == 500
    assert "private detail" not in response.get_data(as_text=True)


def test_the_saved_classifier_is_complete():
    assert WEIGHTS.shape == (768,)
    assert np.isfinite(WEIGHTS).all()
    assert 0 < MODEL["threshold"] < 1
