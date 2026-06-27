"""BaseAgent — shared interface that all research agents inherit."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod

from fractalmd.core.llm import LLMClient
from fractalmd.core.types import AgentInput, AgentResult


class BaseAgent(ABC):
    """Abstract base for all research agents.

    Every agent receives an AgentInput, communicates with an LLM,
    and returns an AgentResult. The base provides LLM access and
    prompt-building helpers.
    """

    def __init__(self, llm: LLMClient, config=None):
        self.llm = llm
        self.config = config

    @abstractmethod
    def run(self, input: AgentInput) -> AgentResult:
        """Execute this agent's core function."""
        ...

    def query(self, prompt: str, system: str | None = None) -> str:
        """Send a prompt to the LLM and return the text response."""
        return self.llm.complete(prompt=prompt, system_prompt=system)

    def query_json(self, prompt: str, system: str | None = None) -> dict:
        """Send a prompt and parse the response as JSON."""
        return self.llm.complete_json(prompt=prompt, system_prompt=system)

    def build_prompt(self, template_name: str, **kwargs) -> str:
        """Build a prompt from a named template."""
        from fractalmd.prompts.templates import get_template
        return get_template(template_name, **kwargs)
