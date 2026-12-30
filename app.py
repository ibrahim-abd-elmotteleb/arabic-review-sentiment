"""Flask API:  python app.py"""

import re

from flask import Flask, jsonify, request

import embedding
import subjectivity
from classifier import is_positive
from wrangle_utils import clean_text

NOT_AN_OPINION = "هذه معلومة وليست رأيا، من فضلك أدخل رأيك"
POSITIVE, NEGATIVE = "ايجابي", "سلبي"
MAX_LENGTH = 5000
ARABIC = re.compile("[\u0621-\u064a]")

app = Flask(__name__)


def classify(review: str) -> str | None:
    """Return the sentiment in Arabic, or None if the review has no Arabic text."""
    if not ARABIC.search(review):
        return None
    text = clean_text(review)
    if not text:
        return None
    if subjectivity.is_fact(text):
        return NOT_AN_OPINION
    return POSITIVE if is_positive(embedding.embed(text)) else NEGATIVE


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    review = data.get("review") if isinstance(data, dict) else None
    if not isinstance(review, str) or not review.strip():
        return jsonify(error="Send a review as text."), 400
    if len(review) > MAX_LENGTH:
        return jsonify(error=f"The review is longer than {MAX_LENGTH} characters."), 400
    try:
        prediction = classify(review)
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="The prediction failed. See the server log."), 500
    if prediction is None:
        return jsonify(error="The review has no Arabic text."), 400
    return jsonify(prediction=prediction)


if __name__ == "__main__":
    print("Loading the language models. The first run downloads them.")
    subjectivity.load()
    embedding.load()
    app.run(host="127.0.0.1", port=5000)
