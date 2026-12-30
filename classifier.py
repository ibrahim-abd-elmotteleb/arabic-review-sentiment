"""The trained logistic regression.

The weights are stored as plain numbers, so they load with any library version and, unlike a pickle
file, cannot run code. `notebooks/train_model.ipynb` shows how scikit-learn trained them.
"""

import json
from pathlib import Path

import numpy as np

MODEL = json.loads((Path(__file__).parent / "models" / "classifier.json").read_text())
WEIGHTS = np.array(MODEL["weights"])


def positive_probability(embedding: np.ndarray) -> float:
    score = float(embedding @ WEIGHTS + MODEL["bias"])
    return 1 / (1 + np.exp(-score))


def is_positive(embedding: np.ndarray) -> bool:
    return positive_probability(embedding) >= MODEL["threshold"]
