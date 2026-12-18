"""Provider presets. Ollama, Gemini, Hugging Face, Groq and OpenRouter all expose
OpenAI-compatible endpoints, so one client covers them; Anthropic is handled separately."""
import os
from dataclasses import dataclass

import httpx

from app import config  # noqa: F401  (loads .env)


@dataclass(frozen=True)
class Provider:
    name: str
    label: str
    base_url: str
    key_env: str | None
    model_env: str
    default_model: str
    base_url_env: str | None = None
    needs_key: bool = True


PROVIDERS: dict[str, Provider] = {p.name: p for p in [
    Provider("ollama", "Ollama (local)", "http://localhost:11434/v1", None,
             "OLLAMA_MODEL", "llama3.2", base_url_env="OLLAMA_BASE_URL", needs_key=False),
    Provider("gemini", "Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/",
             "GEMINI_API_KEY", "GEMINI_MODEL", "gemini-2.5-flash"),
    Provider("huggingface", "Hugging Face Inference", "https://router.huggingface.co/v1",
             "HF_TOKEN", "HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
    Provider("groq", "Groq", "https://api.groq.com/openai/v1",
             "GROQ_API_KEY", "GROQ_MODEL", "llama-3.3-70b-versatile"),
    Provider("openrouter", "OpenRouter", "https://openrouter.ai/api/v1",
             "OPENROUTER_API_KEY", "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"),
    Provider("custom", "Custom OpenAI-compatible", "", "CUSTOM_API_KEY",
             "CUSTOM_MODEL", "", base_url_env="CUSTOM_BASE_URL", needs_key=False),
    Provider("anthropic", "Anthropic Claude", "", "ANTHROPIC_API_KEY",
             "CLAUDE_MODEL", "claude-sonnet-5-5"),
]}


def get(name: str) -> Provider:
    if name not in PROVIDERS:
        raise ValueError(f"Unknown provider '{name}'. Choose from: {', '.join(PROVIDERS)}")
    return PROVIDERS[name]


def base_url(p: Provider) -> str:
    return os.getenv(p.base_url_env, p.base_url) if p.base_url_env else p.base_url


def api_key(p: Provider) -> str | None:
    return os.getenv(p.key_env) if p.key_env else None


def model_for(p: Provider) -> str:
    return os.getenv(p.model_env, p.default_model)


def is_configured(p: Provider) -> bool:
    if p.name == "custom":
        return bool(base_url(p))
    return (not p.needs_key) or bool(api_key(p))


def ollama_models() -> list[str]:
    root = base_url(PROVIDERS["ollama"]).rstrip("/").removesuffix("/v1")
    try:
        r = httpx.get(f"{root}/api/tags", timeout=2)
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def describe() -> list[dict]:
    out = []
    for p in PROVIDERS.values():
        out.append({
            "name": p.name,
            "label": p.label,
            "configured": is_configured(p),
            "default_model": model_for(p),
            "models": ollama_models() if p.name == "ollama" else [],
        })
    return out
