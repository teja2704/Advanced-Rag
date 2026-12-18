"""Retrieve context, then answer with the selected language model."""
import anthropic

from app.config import (
    ANTHROPIC_API_KEY,
    CLAUDE_MODEL,
    DEFAULT_LLM_PROVIDER,
    GEMINI_API_KEY,
    GEMINI_BASE_URL,
    GEMINI_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    provider_is_configured,
)
from app.rag.retriever import search

SYSTEM = """You are a helpful assistant that answers questions using the provided document excerpts.
- Base your answer on the excerpts. If they don't contain the answer, say so plainly.
- Mention the source file name when you rely on an excerpt.
- Be concise and accurate."""

class ProviderNotConfiguredError(Exception):
    """Raised when a selected provider has no server-side credentials."""


def _complete_openai_compatible(
    messages: list[dict], *, base_url: str, api_key: str, model: str
) -> str:
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM}, *messages],
        temperature=0.2,
        max_tokens=1000,
    )
    return response.choices[0].message.content or ""


def _complete_anthropic(messages: list[dict]) -> str:
    if not provider_is_configured("anthropic"):
        raise ProviderNotConfiguredError(
            "Claude is not configured. Add ANTHROPIC_API_KEY to .env and restart the app."
        )
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=CLAUDE_MODEL, max_tokens=1000, system=SYSTEM, messages=messages
    )
    return "".join(block.text for block in response.content if block.type == "text")


def answer(
    question: str, history: list[dict] | None = None, provider: str | None = None
) -> dict:
    hits = search(question)
    context = "\n\n".join(
        f'<excerpt source="{h["source"]}" chunk="{h["chunk"]}">\n{h["text"]}\n</excerpt>'
        for h in hits
    ) or "(no documents indexed)"

    messages = [
        {"role": m["role"], "content": m["content"]}
        for m in (history or [])[-10:]
        if m.get("role") in {"user", "assistant"}
    ]
    messages.append(
        {
            "role": "user",
            "content": f"Document excerpts:\n{context}\n\nQuestion: {question}",
        }
    )

    selected_provider = provider or DEFAULT_LLM_PROVIDER
    if selected_provider == "ollama":
        text = _complete_openai_compatible(
            messages, base_url=OLLAMA_BASE_URL, api_key="ollama", model=OLLAMA_MODEL
        )
    elif selected_provider == "gemini":
        if not provider_is_configured("gemini"):
            raise ProviderNotConfiguredError(
                "Gemini is not configured. Add GEMINI_API_KEY to .env and restart the app."
            )
        text = _complete_openai_compatible(
            messages,
            base_url=GEMINI_BASE_URL,
            api_key=GEMINI_API_KEY,
            model=GEMINI_MODEL,
        )
    elif selected_provider == "anthropic":
        text = _complete_anthropic(messages)
    else:
        raise ValueError("Unknown provider. Choose Ollama, Gemini, or Claude.")
    return {"answer": text, "sources": hits}
