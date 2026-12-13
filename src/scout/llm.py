"""LLM factory + a structured-output helper with retry and optional fallback model."""
import os
from functools import lru_cache
from typing import Optional, Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from . import config  # noqa: F401  (loads .env)

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODELS = {"anthropic": "claude-sonnet-4-5", "openai": "gpt-4o-mini",
                  "google": "gemini-2.0-flash"}


class StructuredOutputError(RuntimeError):
    pass


def _build(model_name: Optional[str] = None):
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    name = model_name or os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=name, temperature=0, max_tokens=4096, timeout=90, max_retries=2)
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=name, temperature=0, timeout=90, max_retries=2)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=name, temperature=0)
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'")


@lru_cache(maxsize=1)
def get_llm():
    return _build()


@lru_cache(maxsize=1)
def get_fallback_llm():
    fb = os.getenv("FALLBACK_MODEL", "").strip()
    return _build(fb) if fb else None


def structured_call(schema: Type[T], system: str, user: str, attempts: int = 2) -> T:
    """Call the model with a Pydantic schema. Retry on malformed output, then try the
    fallback model. Raises StructuredOutputError if everything fails (callers degrade)."""
    last: Exception | None = None
    for model in (get_llm(), get_fallback_llm()):
        if model is None:
            continue
        runnable = model.with_structured_output(schema)
        for _ in range(attempts):
            try:
                out = runnable.invoke([SystemMessage(content=system), HumanMessage(content=user)])
                if out is None:
                    raise ValueError("model returned no structured output")
                return out if isinstance(out, schema) else schema.model_validate(out)
            except Exception as e:  # validation error, parse error, transient API error
                last = e
    raise StructuredOutputError(f"{schema.__name__}: {last}")
