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

<!-- RESULTS -->
*(Run `python -m maa all`; `results/SUMMARY.md` and `results/accuracy_cost.png` are
regenerated. With the default `MAA_PROVIDER=mock` it runs free and scores ~0 — the
mock can't do math; it only exercises the plumbing.)*

The question each run answers: **how many accuracy points does each extra agent/round
buy, and at how many extra tokens?** Multi-agent methods often help on reasoning —
but not always, and the token multiple (5–8×) is real; this harness makes you see
both sides.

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
