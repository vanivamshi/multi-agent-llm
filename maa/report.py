"""Format results/results.json into results/SUMMARY.md (+ optional chart)."""
from __future__ import annotations

import json

from .config import RESULTS

LABEL = {
    "single": "Single (CoT)",
    "self_consistency": "Self-consistency (k votes)",
    "debate": "Debate (n agents × rounds)",
    "solver_critic": "Solver–Critic (+tool)",
}
ORDER = ["single", "self_consistency", "debate", "solver_critic"]


def to_markdown(results: dict) -> str:
    m = results["meta"]
    s = results["systems"]
    names = [x for x in ORDER if x in s] + [x for x in s if x not in ORDER]

    n_done = m.get("n_completed", m["n_problems"])
    stop = m.get("stopped_reason")
    note = f"  _(stopped early: {stop})_" if stop else ""
    lines = [f"# Multi-agent LLM on GSM8K — {m['model']}\n",
             f"{n_done} problems completed · provider **{m['provider']}** · "
             f"total spend **${m['total_usd']}**" + note + "\n",
             "| Pattern | accuracy | Δ vs single | tokens/q | $/q | calls/q | s/q |",
             "|---|---|---|---|---|---|---|"]
    best = max(s[n]["accuracy"] for n in names)
    for n in names:
        r = s[n]
        acc = f"{r['accuracy']*100:.1f}%"
        if abs(r["accuracy"] - best) < 1e-9:
            acc = f"**{acc}**"
        d = r["delta_vs_single"]
        dtxt = "—" if n == "single" else f"{d*100:+.1f} pp"
        lines.append(f"| {LABEL.get(n, n)} | {acc} | {dtxt} | {r['tokens_per_problem']:.0f} "
                     f"| {r['usd_per_problem']:.4f} | {r['calls_per_problem']:.1f} "
                     f"| {r['sec_per_problem']:.1f} |")

    # cost of each accuracy point gained
    lines.append("")
    base = s.get("single", {})
    for n in names:
        if n == "single" or "single" not in s:
            continue
        dpp = (s[n]["accuracy"] - base["accuracy"]) * 100
        extra_tok = s[n]["tokens_per_problem"] - base["tokens_per_problem"]
        if dpp > 0:
            lines.append(f"- **{LABEL.get(n, n)}**: {dpp:+.1f} pp for "
                         f"{extra_tok:+.0f} tokens/q ({s[n]['tokens_per_problem']/max(base['tokens_per_problem'],1):.1f}× tokens).")
        else:
            lines.append(f"- **{LABEL.get(n, n)}**: {dpp:+.1f} pp despite "
                         f"{s[n]['tokens_per_problem']/max(base['tokens_per_problem'],1):.1f}× tokens — "
                         "coordination didn't pay off here.")
    return "\n".join(lines) + "\n"


def _chart(results: dict):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    s = results["systems"]
    names = [x for x in ORDER if x in s]
    xs = [s[n]["tokens_per_problem"] for n in names]
    ys = [s[n]["accuracy"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(xs, ys, s=60, color="#4C78A8")
    for n, x, y in zip(names, xs, ys):
        ax.annotate(LABEL.get(n, n), (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("tokens per problem (cost)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"Accuracy vs cost on GSM8K ({results['meta']['model']})")
    fig.tight_layout()
    p = RESULTS / "accuracy_cost.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    return [str(p)]


def run(verbose: bool = True) -> str:
    results = json.loads((RESULTS / "results.json").read_text())
    md = to_markdown(results)
    (RESULTS / "SUMMARY.md").write_text(md)
    charts = _chart(results)
    if verbose:
        print(md)
        if charts:
            print("chart:", ", ".join(charts))
    return md
