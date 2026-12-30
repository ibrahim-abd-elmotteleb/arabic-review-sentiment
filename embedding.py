"""Turns Arabic text into a vector with MARBERT."""

from functools import cache

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "UBC-NLP/MARBERT"
# The main version uses an old file format that current PyTorch refuses to open. This one holds the
# same weights in the safe format, converted by Hugging Face (pull request 1 on the model's page).
REVISION = "e87e02e3d215740ba1f13793ea1294bcda08d1c5"


@cache
def load():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL_NAME, revision=REVISION, use_safetensors=True)
    return tokenizer, model.eval()


def embed(text: str) -> np.ndarray:
    tokenizer, model = load()
    # MARBERT reads at most 512 tokens, so longer reviews are cut.
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        output = model(**inputs)
    return output.last_hidden_state[0, 0].numpy()  # the vector of the first ([CLS]) token
