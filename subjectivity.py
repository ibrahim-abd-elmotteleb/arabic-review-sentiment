"""Tells opinions from plain facts."""

from functools import cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "GroNLP/mdebertav3-subjectivity-arabic"
OBJECTIVE = 0  # the model's label for a plain fact
FACT_THRESHOLD = 0.80


@cache
def load():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    return tokenizer, AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()


def is_fact(text: str) -> bool:
    tokenizer, model = load()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        probabilities = model(**inputs).logits.softmax(dim=1)[0]
    return probabilities[OBJECTIVE].item() >= FACT_THRESHOLD
