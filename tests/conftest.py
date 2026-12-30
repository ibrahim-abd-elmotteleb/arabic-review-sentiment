"""Lets the tests run without PyTorch and the two large language models."""

import sys
from types import SimpleNamespace

sys.modules["embedding"] = SimpleNamespace(embed=None, load=None)
sys.modules["subjectivity"] = SimpleNamespace(is_fact=None, load=None)
