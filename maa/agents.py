"""Lightweight agent abstraction: a named role with a system prompt.

An Agent is just a (name, system-prompt) pair bound to the shared LLM client. The
orchestration patterns in orchestrate.py compose these agents into single-agent,
self-consistency, debate, and solver-critic workflows.
"""
from __future__ import annotations

from dataclasses import dataclass

from .llm import LLMClient, Usage

SOLVER_SYS = (
    "You are a careful math solver. Think step by step with concise reasoning. "
    "You may compute arithmetic by writing <calc>EXPR</calc> (only numbers and "
    "+ - * / // % ** and parentheses). Always finish with a final line exactly in "
    "the form: 'The answer is <number>'."
)

CRITIC_SYS = (
    "You are a meticulous math critic. Given a problem and a proposed solution, "
    "check every arithmetic step and the logic. If the solution is fully correct, "
    "reply with exactly 'APPROVE'. Otherwise, briefly list the specific error(s) "
    "and how to fix them. Do not solve it yourself in full."
)


@dataclass
class Agent:
    name: str
    system: str
    client: LLMClient

    def act(self, user: str, temperature: float = 0.0, max_tokens: int = 640,
            tag: str = "") -> tuple[str, Usage]:
        out = self.client.chat([{"role": "user", "content": user}], system=self.system,
                               temperature=temperature, max_tokens=max_tokens,
                               tag=f"{self.name}:{tag}")
        return out["text"], out["usage"]
