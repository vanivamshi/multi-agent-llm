"""Orchestration patterns, from one agent to many.

Each pattern takes (client, question) and returns a Result with the final numeric
prediction, the full transcript, token/USD usage, and pattern-specific metadata.
Grading happens in eval.py; nothing here peeks at the gold answer.

Patterns
  single           one solver, chain-of-thought.                      (baseline)
  self_consistency k independent solves, majority vote.               (scaling 1 role)
  debate           n solvers answer, then revise seeing peers, R rounds, vote.
  solver_critic    solver (+calculator tool) reviewed by a critic; revise on reject.
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field

from .agents import CRITIC_SYS, SOLVER_SYS, Agent
from .llm import LLMClient, Usage
from .tasks import extract_pred
from .tools import run_tool_calls


@dataclass
class Result:
    pred: float | None
    transcript: list[dict] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    meta: dict = field(default_factory=dict)


def _majority(preds: list[float | None]) -> float | None:
    vals = [round(p, 4) for p in preds if p is not None]
    if not vals:
        return None
    return Counter(vals).most_common(1)[0][0]


def _apply_tools(text: str) -> tuple[str, int]:
    return run_tool_calls(text)


# --------------------------------------------------------------------------- #
def single(client: LLMClient, question: str, **_) -> Result:
    solver = Agent("solver", SOLVER_SYS, client)
    text, u = solver.act(question, temperature=0.0, tag="single")
    text, ncalc = _apply_tools(text)
    return Result(extract_pred(text), [{"agent": "solver", "text": text}], u,
                  {"tool_calls": ncalc})


def self_consistency(client: LLMClient, question: str, k: int | None = None, **_) -> Result:
    k = k if k is not None else int(os.environ.get("MAA_SC_K", "5"))
    solver = Agent("solver", SOLVER_SYS, client)
    usage, preds, transcript = Usage(), [], []
    for i in range(k):
        text, u = solver.act(question, temperature=0.7, tag=f"sc{i}")
        text, _ = _apply_tools(text)
        usage.add(u)
        preds.append(extract_pred(text))
        transcript.append({"agent": f"solver#{i}", "text": text})
    pred = _majority(preds)
    return Result(pred, transcript, usage,
                  {"k": k, "votes": [p for p in preds], "agreement": _agreement(preds)})


def _agreement(preds):
    vals = [round(p, 4) for p in preds if p is not None]
    if not vals:
        return 0.0
    return Counter(vals).most_common(1)[0][1] / len(preds)


def debate(client: LLMClient, question: str, n_agents: int | None = None,
           rounds: int | None = None, **_) -> Result:
    n_agents = n_agents if n_agents is not None else int(os.environ.get("MAA_DEBATE_AGENTS", "3"))
    rounds = rounds if rounds is not None else int(os.environ.get("MAA_DEBATE_ROUNDS", "2"))
    agents = [Agent(f"agent{j}", SOLVER_SYS, client) for j in range(n_agents)]
    usage, transcript = Usage(), []
    answers = [None] * n_agents          # latest full text per agent
    for r in range(rounds):
        new_answers = []
        for j, ag in enumerate(agents):
            if r == 0:
                prompt = question
            else:
                others = "\n\n".join(
                    f"Solution from {agents[o].name}:\n{answers[o]}"
                    for o in range(n_agents) if o != j)
                prompt = (f"{question}\n\nHere are other agents' solutions:\n\n{others}\n\n"
                          "Critique them and your own, then give your best updated "
                          "solution. End with 'The answer is <number>'.")
            text, u = ag.act(prompt, temperature=0.6, tag=f"r{r}")
            text, _ = _apply_tools(text)
            usage.add(u)
            new_answers.append(text)
            transcript.append({"agent": ag.name, "round": r, "text": text})
        answers = new_answers
    preds = [extract_pred(a) for a in answers]
    return Result(_majority(preds), transcript, usage,
                  {"n_agents": n_agents, "rounds": rounds, "agreement": _agreement(preds)})


def solver_critic(client: LLMClient, question: str, max_rounds: int | None = None, **_) -> Result:
    max_rounds = max_rounds if max_rounds is not None else int(os.environ.get("MAA_CRITIC_ROUNDS", "2"))
    solver = Agent("solver", SOLVER_SYS, client)
    critic = Agent("critic", CRITIC_SYS, client)
    usage, transcript = Usage(), []
    revisions, approved = 0, False

    text, u = solver.act(question, temperature=0.0, tag="draft")
    text, ncalc = _apply_tools(text)
    usage.add(u)
    transcript.append({"agent": "solver", "text": text})
    total_calc = ncalc

    for r in range(max_rounds):
        review, u = critic.act(f"Problem:\n{question}\n\nProposed solution:\n{text}",
                               temperature=0.0, tag=f"review{r}")
        usage.add(u)
        transcript.append({"agent": "critic", "round": r, "text": review})
        if review.strip().upper().startswith("APPROVE"):
            approved = True
            break
        revise = (f"{question}\n\nYour previous solution:\n{text}\n\n"
                  f"A critic found issues:\n{review}\n\nFix them and give a corrected "
                  "solution. End with 'The answer is <number>'.")
        text, u = solver.act(revise, temperature=0.0, tag=f"revise{r}")
        text, ncalc = _apply_tools(text)
        total_calc += ncalc
        usage.add(u)
        revisions += 1
        transcript.append({"agent": "solver", "round": r, "text": text})

    return Result(extract_pred(text), transcript, usage,
                  {"revisions": revisions, "approved": approved, "tool_calls": total_calc})


METHODS = {
    "single": single,
    "self_consistency": self_consistency,
    "debate": debate,
    "solver_critic": solver_critic,
}
