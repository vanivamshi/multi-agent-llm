"""Run the orchestration patterns over GSM8K and measure accuracy vs cost.

Produces results/results.json with, per pattern: accuracy (exact-match on the final
number), tokens and USD per problem, latency, and pattern metadata. A hard USD cap
stops the run early so an API run can't overspend.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

from . import config
from .llm import LLMClient, Usage
from .orchestrate import METHODS
from .tasks import is_correct, load_gsm8k


def _process(prob, methods, client) -> list[dict]:
    recs = []
    for m in methods:
        t = time.perf_counter()
        res = METHODS[m](client, prob.question)
        dt = time.perf_counter() - t
        recs.append({
            "method": m,
            "correct": bool(is_correct(res.pred, prob.gold)),
            "pred": res.pred, "gold": prob.gold,
            "usage": res.usage.as_dict(), "seconds": dt, "meta": res.meta,
        })
    return recs


def run(methods=None, n: int = 50, workers: int = 4, max_usd: float = 5.0,
        verbose: bool = True) -> dict:
    config.seed_everything()
    methods = methods or list(METHODS.keys())
    problems = load_gsm8k(n)
    client = LLMClient()
    if verbose:
        print(f"[eval] provider={client.provider} model={client.model} "
              f"problems={len(problems)} methods={methods} cap=${max_usd}")

    agg = {m: {"n": 0, "correct": 0, "usage": Usage(), "seconds": 0.0,
               "meta": {}} for m in methods}
    per_problem = []
    spent = 0.0
    stopped = None            # None | "budget" | "quota" | "error"

    def worker(idx_prob):
        try:
            return idx_prob[0], _process(idx_prob[1], methods, client), None
        except Exception as e:  # noqa: BLE001 - keep partial results on API failures
            return idx_prob[0], None, str(e)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(worker, (i, p)) for i, p in enumerate(problems)]
        for fut in futures:
            i, recs, err = fut.result()
            if err is not None:
                low = err.lower()
                if "429" in err or "quota" in low or "rate" in low:
                    if stopped is None and verbose:
                        print(f"[eval] stopping: provider quota/rate limit hit on "
                              f"problem {i} ({err[:80]})")
                    stopped = stopped or "quota"
                else:
                    stopped = stopped or "error"
                    if verbose:
                        print(f"[eval] problem {i} failed: {err[:120]}")
                continue
            per_problem.append({"i": i, "recs": recs})
            for r in recs:
                a = agg[r["method"]]
                a["n"] += 1
                a["correct"] += int(r["correct"])
                a["usage"].add(Usage(**{k: r["usage"][k] for k in
                                        ("prompt_tokens", "completion_tokens", "calls")}))
                a["usage"].usd += r["usage"]["usd"]
                a["seconds"] += r["seconds"]
            spent = sum(a["usage"].usd for a in agg.values())
            if spent >= max_usd and stopped is None:
                stopped = "budget"
                if verbose:
                    print(f"[eval] budget cap ${max_usd} reached (${spent:.3f})")
            if stopped is not None:
                for f in futures:
                    f.cancel()

    systems = {}
    for m, a in agg.items():
        nn = max(a["n"], 1)
        systems[m] = {
            "n": a["n"],
            "accuracy": round(a["correct"] / nn, 4),
            "correct": a["correct"],
            "tokens_per_problem": round(a["usage"].total_tokens / nn, 1),
            "usd_per_problem": round(a["usage"].usd / nn, 6),
            "total_usd": round(a["usage"].usd, 4),
            "calls_per_problem": round(a["usage"].calls / nn, 2),
            "sec_per_problem": round(a["seconds"] / nn, 2),
        }

    base = systems.get("single", {}).get("accuracy", 0.0)
    for m in systems:
        systems[m]["delta_vs_single"] = round(systems[m]["accuracy"] - base, 4)

    results = {
        "meta": {"provider": client.provider, "model": client.model,
                 "n_problems": len(problems),
                 "n_completed": systems[methods[0]]["n"] if methods else 0,
                 "methods": methods,
                 "total_usd": round(sum(a["usage"].usd for a in agg.values()), 4),
                 "stopped_reason": stopped},
        "systems": systems,
    }
    out = config.RESULTS / "results.json"
    out.write_text(json.dumps(results, indent=2))
    # keep a few transcripts for inspection (no gold leakage concerns; local only)
    (config.RESULTS / "transcripts.json").write_text(
        json.dumps(per_problem[:5], indent=2, default=str))
    if verbose:
        print(f"[eval] wrote {out}  total=${results['meta']['total_usd']}")
    return results
