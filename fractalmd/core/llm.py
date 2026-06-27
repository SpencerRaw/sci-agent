"""LLM client: unified interface over Anthropic, OpenAI, DeepSeek, and GLM APIs."""

from __future__ import annotations

import json
import logging
from fractalmd.config import LLMConfig, LLMProvider
from fractalmd.utils.retry import retry

logger = logging.getLogger("fractalmd.llm")


class LLMClient:
    """Unified LLM interface.

    Agents call complete() to get text back. Provider-specific details
    (auth, endpoints, response parsing) are encapsulated here.

    Supported providers:
      - Anthropic (Claude) — native Messages API
      - OpenAI (GPT-4o, etc.) — Chat Completions API
      - DeepSeek (V4 Pro) — OpenAI-compatible Chat Completions
      - GLM / ZhipuAI (GLM 5.2) — OpenAI-compatible Chat Completions
    """

    def __init__(self, config: LLMConfig):
        self.config = config

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        response_format: str | None = None,
    ) -> str:
        """Send a prompt and return the complete text response."""
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})

        extra = {}
        if response_format == "json_object":
            extra["response_format"] = {"type": "json_object"}

        return self._call_api(msgs, extra)

    def complete_json(self, prompt: str, system_prompt: str | None = None) -> dict:
        """Send a prompt and parse the response as JSON."""
        text = self.complete(prompt, system_prompt, response_format="json_object")
        return json.loads(text)

    @retry(max_attempts=3, base_delay=2.0, exceptions=(Exception,))
    def _call_api(self, messages: list[dict], extra: dict) -> str:
        """Route to the right provider and extract text."""
        provider = self.config.provider
        logger.info(f"LLM call: provider={provider.value} model={self.config.model}")
        if provider == LLMProvider.ANTHROPIC:
            return self._call_anthropic(messages, extra)
        elif provider == LLMProvider.DEEPSEEK:
            return self._call_openai_compatible(
                messages, extra,
                api_key=self.config.api_key_deepseek,
                base_url=self.config.api_base_deepseek,
            )
        elif provider == LLMProvider.GLM:
            return self._call_openai_compatible(
                messages, extra,
                api_key=self.config.api_key_glm,
                base_url=self.config.api_base_glm,
            )
        else:
            return self._call_openai(messages, extra)

    def _call_anthropic(self, messages: list[dict], extra: dict) -> str:
        import anthropic

        client = anthropic.Anthropic(api_key=self.config.api_key_anthropic)
        system = None
        user_msgs = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                user_msgs.append(m)

        kwargs = dict(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            messages=user_msgs,
        )
        if system:
            kwargs["system"] = system

        resp = client.messages.create(**kwargs)
        return resp.content[0].text

    def _call_openai(self, messages: list[dict], extra: dict) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.config.api_key_openai)
        kwargs = dict(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            messages=messages,
        )
        kwargs.update(extra)

        resp = client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content

    def _call_openai_compatible(
        self,
        messages: list[dict],
        extra: dict,
        api_key: str,
        base_url: str,
    ) -> str:
        """Generic OpenAI-compatible API call for DeepSeek, GLM, etc."""
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url)
        kwargs = dict(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            messages=messages,
        )
        kwargs.update(extra)

        resp = client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content
