# multi-agent-llm

**When does adding more agents actually help?** This repo implements four LLM
orchestration patterns — from a single agent to a multi-agent debate — and measures
each one's **accuracy vs token cost** on [GSM8K](https://github.com/openai/grade-school-math)
math word problems, so the trade-off is a number, not a vibe.

The LLM client is **stdlib-only** (urllib, no SDK) and provider-agnostic
(OpenAI / Anthropic / a free mock), with a disk cache so reruns never re-spend and a
hard USD cap so a run can't overspend.

```bash
pip install -e .
MAA_PROVIDER=openai MAA_MODEL=gpt-4o-mini OPENAI_API_KEY=sk-... \
  python -m maa all 100 --usd 3        # 100 problems, stop at $3
```

## The four patterns (`maa/orchestrate.py`)

| Pattern | Agents | Idea |
|---|---|---|
| **Single (CoT)** | 1 | one solver, chain-of-thought — the baseline |
| **Self-consistency** | 1 role × k | k independent solves at temperature, majority vote |
| **Debate** | n solvers × R rounds | agents answer, then revise after seeing peers; vote |
| **Solver–Critic** | 2 roles | solver (+ calculator tool) reviewed by a critic; revise on reject |

All four share the same solver prompt and grader, so the only variable is the
*coordination structure*. Self-consistency scales one role; debate and solver–critic
add **role specialization** and **cross-agent verification**.

## Results

Real run: **30 GSM8K problems**, provider Gemini (`gemini-flash-lite-latest`), total
spend **$0.04**. Reproduce with `python -m maa all`; `results/SUMMARY.md` +
`results/accuracy_cost.png` are regenerated. (With the default `MAA_PROVIDER=mock` it
runs free and scores ~0 — the mock can't do math; it only exercises the plumbing.)

| Pattern | accuracy | Δ vs single | tokens/q | calls/q | $/q |
|---|---|---|---|---|---|
| **Single (CoT)** | **96.7%** | — | 315 | 1.0 | 0.0001 |
| Self-consistency (k=5) | 93.3% | −3.3 pp | 1630 | 5.0 | 0.0005 |
| Debate (3 agents × 2 rounds) | 96.7% | +0.0 pp | 3256 | 6.0 | 0.0007 |
| Solver–Critic (+tool) | 96.7% | +0.0 pp | 794 | 2.2 | 0.0002 |

**The honest finding: more agents ≠ more accuracy here.** A capable base model already
solves 96.7% of these problems single-agent, so there is almost no headroom — and the
multi-agent patterns spend **2.5× – 10× the tokens for zero accuracy gain**
(self-consistency even flipped one problem the wrong way). Coordination pays off most
on *harder* tasks or *weaker* base models; on a near-saturated benchmark it is mostly
cost. The value of this harness is that it tells you *which regime you're in* instead
of assuming multi-agent always wins.

> **Read the error bars.** N = 30, so one problem ≈ 3.3 pp: none of the deltas above
> is statistically significant — the takeaway is "no meaningful lift at high cost,"
> not a precise ranking. The run was small because the available API key was a
> free-tier Gemini key (20 requests/day per model); the code runs the full 100+
> problem sweep unchanged on any higher-quota OpenAI / Anthropic / Gemini key.

## How a pattern works (debate, as an example)
1. **Round 0:** `n` solver agents each answer independently (temperature > 0 for
   diversity).
2. **Rounds 1..R:** each agent is shown the *other* agents' latest solutions and asked
   to critique them and produce an updated answer.
3. **Aggregate:** majority vote over the final round's extracted answers.

`solver_critic` instead uses two *specialized* roles: the solver may call a calculator
(`<calc>…</calc>`, evaluated by a sandboxed AST — no `eval`), and a critic either
replies `APPROVE` or lists concrete errors that trigger a bounded revision loop.

## Reproduce

Requirements: Python ≥ 3.10, `numpy` (`matplotlib` optional). No LLM SDK needed.

```bash
python -m venv --system-site-packages .venv && . .venv/bin/activate
pip install -e .

# data (one file)
mkdir -p data && curl -s -o data/gsm8k_test.jsonl \
  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl

# free dry run (mock provider, scores ~0, no network)
python -m maa all 5

# real run — set a provider, model, key, and a spend cap
export MAA_PROVIDER=openai MAA_MODEL=gpt-4o-mini OPENAI_API_KEY=sk-...
#   or: MAA_PROVIDER=anthropic MAA_MODEL=claude-3-5-haiku-latest ANTHROPIC_API_KEY=...
python -m maa all 100 --usd 3

python -m pytest -q            # 9 tests, mock-only, no network/cost
```

### Configuration (environment, see `maa/config.py`)
`MAA_PROVIDER` · `MAA_MODEL` · `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` ·
`MAA_PRICE="in,out"` (USD/1M tokens, to override the built-in price table) ·
`MAA_SEED` · `MAA_CACHE`. **Keys are read only from the environment — never written to
disk, logged, or committed** (`.env`/`*.key` are gitignored).

## Project layout
```
maa/
  config.py     paths, provider/model, pricing, seed
  llm.py        stdlib REST client (mock/openai/anthropic) + cache + usage/cost
  tools.py      sandboxed calculator + <calc> tool-call protocol
  tasks.py      GSM8K load, gold parsing, answer extraction, grading
  agents.py     Agent (role + system prompt); solver & critic prompts
  orchestrate.py single / self_consistency / debate / solver_critic
  eval.py       run over GSM8K, grade, accumulate accuracy & cost, USD cap
  report.py     results/SUMMARY.md + accuracy-vs-cost chart
tests/test_maa.py   9 unit tests (mock provider, offline)
```

## Design & honesty notes
- **Only task content is sent to the provider** — no keys, personal data, or file
  paths. Grading happens locally; the gold answer is never shown to an agent.
- **Caching preserves a method's *intrinsic* token cost** (so "tokens/problem" is the
  method's real cost, not an artifact of cache hits); the cache only prevents
  re-spending on reruns.
- **Exact-match grading** on the final number (prefers an explicit "answer is X", else
  the last number). This slightly under-counts answers phrased oddly — same rule for
  every pattern, so comparisons are fair.
- **Small N has wide error bars.** Accuracy on 100 problems has a ±~5 pp 1-sigma band;
  treat small deltas with caution (the report flags when a method costs more for no
  gain).

## Extensions
- A router/orchestrator agent that *chooses* a pattern per problem (easy → single,
  hard → debate) to spend tokens where they help.
- More tools (Python, retrieval) and a tool-augmented critic.
- Other benchmarks (MMLU, MATH, a tool-use suite) via the same `tasks.py` interface.
- Bootstrap confidence intervals on the accuracy deltas.
