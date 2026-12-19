"""CLI:

    python -m maa data                 # check GSM8K is present
    python -m maa eval  [N] [--usd C]  # run patterns on N problems (cap $C)
    python -m maa report               # format results -> SUMMARY.md (+chart)
    python -m maa all   [N] [--usd C]  # eval then report

Provider/model/key come from the environment (see maa/config.py). With the default
provider=mock it runs free (and scores ~0 — mock can't do math); set
MAA_PROVIDER + a key for real numbers.
"""
from __future__ import annotations

import sys

from .config import DATA


def _check_data() -> bool:
    ok = (DATA / "gsm8k_test.jsonl").exists()
    print(f"[data] gsm8k_test.jsonl: {'ok' if ok else 'MISSING'}")
    if not ok:
        print("Download: curl -s -o data/gsm8k_test.jsonl "
              "https://raw.githubusercontent.com/openai/grade-school-math/master/"
              "grade_school_math/data/test.jsonl")
    return ok


def _parse(args):
    n, usd = 50, 5.0
    rest = []
    i = 0
    while i < len(args):
        if args[i] == "--usd" and i + 1 < len(args):
            usd = float(args[i + 1]); i += 2
        else:
            rest.append(args[i]); i += 1
    if rest and rest[0].isdigit():
        n = int(rest[0])
    return n, usd


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    cmd = args[0] if args else "all"
    n, usd = _parse(args[1:])

    if cmd == "data":
        return 0 if _check_data() else 1
    if cmd in ("eval", "all"):
        if not _check_data():
            return 1
        from .eval import run as run_eval
        run_eval(n=n, max_usd=usd)
        if cmd == "all":
            from .report import run as run_report
            run_report()
        return 0
    if cmd == "report":
        from .report import run as run_report
        run_report()
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
