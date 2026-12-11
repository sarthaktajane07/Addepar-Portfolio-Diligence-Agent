"""LLM factory supporting Gemini, OpenAI, and deterministic FakeLLM mode."""

from __future__ import annotations

import os
from typing import Any, Sequence

from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeLLM(BaseChatModel):
    """Deterministic fake chat model for offline tests and CI without API keys."""

    canned_response: str = (
        "Deterministic FakeLLM diligence summary: All numeric checks were computed "
        "by deterministic tools. Review flagged IPS clause citations."
    )

    @property
    def _llm_type(self) -> str:
        return "fake-diligence-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        msg = AIMessage(content=self.canned_response)
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> FakeLLM:
        return self


def get_llm(temperature: float = 0.0) -> BaseChatModel:
    """Return a configured LangChain chat model (FakeLLM, Gemini, or OpenAI)."""
    load_dotenv()

    if os.getenv("USE_FAKE_LLM", "0").strip().lower() in {"1", "true", "yes"}:
        return FakeLLM()

    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    model = os.getenv("LLM_MODEL", "").strip()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model or "gemini-3.5-flash-lite",
            temperature=temperature,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model or "gpt-4o-mini",
            temperature=temperature,
        )

    raise ValueError(f"Unsupported LLM_PROVIDER '{provider}'. Expected 'gemini' or 'openai'.")
