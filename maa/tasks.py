"""GSM8K loading, gold-answer parsing, and grading.

GSM8K gold answers end with a line '#### N'. Model predictions are graded by
extracting the final numeric answer (prefer an explicit 'answer is X', else the
last number) and comparing to the gold number exactly.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .config import DATA

_NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")
_ANSWER_IS = re.compile(r"answer\s*(?:is|:|=)\s*\$?(-?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)


@dataclass
class Problem:
    question: str
    gold: float


def _to_number(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def gold_answer(answer_field: str) -> float | None:
    m = re.search(r"####\s*(.+)", answer_field)
    return _to_number(m.group(1)) if m else None


def extract_pred(text: str) -> float | None:
    """Final numeric answer from a model response."""
    m = _ANSWER_IS.search(text)
    if m:
        return _to_number(m.group(1))
    nums = _NUM.findall(text)
    return _to_number(nums[-1]) if nums else None


def is_correct(pred: float | None, gold: float | None, tol: float = 1e-4) -> bool:
    return pred is not None and gold is not None and abs(pred - gold) <= tol


def load_gsm8k(n: int | None = None, path: Path | None = None) -> list[Problem]:
    p = Path(path or DATA / "gsm8k_test.jsonl")
    out = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            g = gold_answer(row["answer"])
            if g is not None:
                out.append(Problem(question=row["question"], gold=g))
            if n is not None and len(out) >= n:
                break
    return out
