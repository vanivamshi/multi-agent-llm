"""maa — multi-agent LLM orchestration patterns, evaluated on GSM8K.

Modules: config, llm, tools, tasks, agents, orchestrate, eval, report.
"""
from .agents import Agent
from .llm import LLMClient, Usage
from .orchestrate import METHODS, Result

__version__ = "0.1.0"
__all__ = ["Agent", "LLMClient", "Usage", "METHODS", "Result"]
