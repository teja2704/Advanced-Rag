from collections.abc import Iterator
from functools import lru_cache

from app import config
from app.llm import providers


class LLMError(RuntimeError):
    """Raised with a human-readable message the UI can show directly."""


@lru_cache(maxsize=16)
def _openai_client(base_url: str, api_key: str):
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key=api_key, timeout=180)


def check_ready(provider: str | None = None, model: str | None = None):
    """Validate provider/model/key up front so misconfiguration fails fast with a clear message."""
    try:
        p = providers.get(provider or config.DEFAULT_PROVIDER)
    except ValueError as e:
        raise LLMError(str(e)) from e
    mdl = model or providers.model_for(p)
    if not mdl:
        raise LLMError(f"No model set for {p.label}. Set {p.model_env} in .env or type a model name in the UI.")
    key = providers.api_key(p)
    if p.needs_key and not key:
        raise LLMError(f"{p.label} needs {p.key_env}. Add it to your .env file and restart.")
    return p, mdl, key


def _wrap(p, mdl: str, e: Exception) -> LLMError:
    hint = ""
    if p.name == "ollama":
        hint = f" Is Ollama running, and have you pulled the model (`ollama pull {mdl}`)?"
    return LLMError(f"{p.label} request failed: {e}.{hint}")


def complete(system: str, messages: list[dict], provider: str | None = None,
             model: str | None = None, max_tokens: int = 1500, temperature: float = 0.2) -> str:
    p, mdl, key = check_ready(provider, model)
    try:
        if p.name == "anthropic":
            import anthropic
            resp = anthropic.Anthropic(api_key=key).messages.create(
                model=mdl, max_tokens=max_tokens, system=system,
                messages=messages, temperature=temperature)
            return "".join(b.text for b in resp.content if b.type == "text")
        client = _openai_client(providers.base_url(p), key or "none")
        resp = client.chat.completions.create(
            model=mdl, messages=[{"role": "system", "content": system}, *messages],
            max_tokens=max_tokens, temperature=temperature)
        return resp.choices[0].message.content or ""
    except Exception as e:
        raise _wrap(p, mdl, e) from e


def stream_complete(system: str, messages: list[dict], provider: str | None = None,
                    model: str | None = None, max_tokens: int = 2000,
                    temperature: float = 0.2) -> Iterator[str]:
    """Yield the answer text piece by piece."""
    p, mdl, key = check_ready(provider, model)
    try:
        if p.name == "anthropic":
            import anthropic
            with anthropic.Anthropic(api_key=key).messages.stream(
                    model=mdl, max_tokens=max_tokens, system=system,
                    messages=messages, temperature=temperature) as s:
                yield from s.text_stream
            return
        client = _openai_client(providers.base_url(p), key or "none")
        stream = client.chat.completions.create(
            model=mdl, messages=[{"role": "system", "content": system}, *messages],
            max_tokens=max_tokens, temperature=temperature, stream=True)
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception as e:
        raise _wrap(p, mdl, e) from e
