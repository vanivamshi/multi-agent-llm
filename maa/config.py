"""Configuration: paths, provider/model selection, pricing, determinism.

Secrets come only from the environment and are never written to disk or logged:
  MAA_PROVIDER   mock | openai | anthropic         (default: mock)
  MAA_MODEL      e.g. gpt-4o-mini / claude-haiku-...(provider default otherwise)
  OPENAI_API_KEY / ANTHROPIC_API_KEY               the key for the chosen provider
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("MAA_ROOT", Path(__file__).resolve().parent.parent))
DATA = Path(os.environ.get("MAA_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("MAA_RESULTS", ROOT / "results"))
CACHE = Path(os.environ.get("MAA_CACHE", DATA / "cache"))
for d in (RESULTS, CACHE):
    d.mkdir(parents=True, exist_ok=True)

SEED = int(os.environ.get("MAA_SEED", "0"))


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


PROVIDER = os.environ.get("MAA_PROVIDER", "mock")
_DEFAULT_MODEL = {"mock": "mock-1", "openai": "gpt-4o-mini",
                  "anthropic": "claude-3-5-haiku-latest",
                  "gemini": "gemini-2.0-flash"}
MODEL = os.environ.get("MAA_MODEL", _DEFAULT_MODEL.get(PROVIDER, "mock-1"))

# Approximate USD per 1M tokens (input, output). Override via MAA_PRICE="in,out".
_PRICE = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-flash-latest": (0.30, 2.50),        # approximate (alias to current flash)
    "gemini-flash-lite-latest": (0.10, 0.40),   # approximate (flash-lite class)
    "gemini-1.5-flash": (0.075, 0.30),
    "mock-1": (0.0, 0.0),
}


def price_for(model: str) -> tuple[float, float]:
    if os.environ.get("MAA_PRICE"):
        a, b = os.environ["MAA_PRICE"].split(",")
        return float(a), float(b)
    return _PRICE.get(model, (0.0, 0.0))


REQUEST_TIMEOUT = int(os.environ.get("MAA_TIMEOUT", "90"))
MAX_RETRIES = int(os.environ.get("MAA_RETRIES", "4"))
