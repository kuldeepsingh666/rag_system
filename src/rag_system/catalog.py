"""Which models people can choose, and how to reach them.

To add one, add a line to PROVIDERS. A model's id is "provider/name", where the name is
exactly what the provider's API expects.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from rag_system.embeddings import Embedder, RemoteEmbedder
from rag_system.errors import NotConfigured
from rag_system.http import JsonClient, Send
from rag_system.llm import ChatModel, ClaudeModel, LanguageModel, RemoteModel
from rag_system.models import ModelInfo
from rag_system.quoting import QuotingModel


def _bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"} if key else {}


def _anthropic(key: str) -> dict[str, str]:
    return {"x-api-key": key, "anthropic-version": "2026-10-21"}


@dataclass(frozen=True)
class Provider:
    label: str
    url: str
    setting: str  # what has to be set before it can be used
    models: Mapping[str, str] = field(default_factory=dict)
    embedding_model: str = ""
    kind: type[RemoteModel] = ChatModel
    headers: Callable[[str], dict[str, str]] = _bearer
    takes_effort: bool = True


PROVIDERS = {
    "openai": Provider(
        "OpenAI",
        "https://api.openai.com/v1",
        "OPENAI_API_KEY",
        {
            "gpt-6-luna": "GPT-6 Luna (fast)",
            "gpt-6.2-sol": "GPT-6.2 Sol (balanced)",
            "gpt-6.3-astra": "GPT-6.3 Astra (strongest)",
        },
        embedding_model="text-embedding-3-small",
    ),
    "anthropic": Provider(
        "Anthropic",
        "https://api.anthropic.com/v1",
        "ANTHROPIC_API_KEY",
        {
            "claude-haiku-5-5": "Claude Haiku 5.5 (fast)",
            "claude-sonnet-5-6": "Claude Sonnet 5.6 (balanced)",
            "claude-opus-5-6": "Claude Opus 5.6 (strong)",
            "claude-fable-5-2": "Claude Fable 5.2 (strongest)",
        },
        kind=ClaudeModel,
        headers=_anthropic,
    ),
    "google": Provider(
        "Google",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
        {
            "gemini-helium": "Gemini Helium (fast)",
            "gemini-4-neon": "Gemini 4 Neon (balanced)",
            "gemini-4-carbon": "Gemini 4 Carbon (strongest)",
        },
        embedding_model="gemini-embedding-001",
    ),
    # Any other server that speaks OpenAI's API. Its address and models come from settings.
    "custom": Provider("Your server", "", "RAG_CUSTOM_URL", takes_effort=False),
}


@dataclass(frozen=True)
class Access:
    """How to reach providers: keys by provider name, and a way to send requests."""

    keys: Mapping[str, str]
    send: Send
    custom_url: str = ""
    effort: str = "low"
    max_retries: int = 2
    extra_headers: Mapping[str, str] = field(default_factory=dict)

    def can_use(self, provider: str) -> bool:
        return bool(self.custom_url if provider == "custom" else self.keys.get(provider))

    def client(self, name: str) -> JsonClient:
        provider = PROVIDERS[name]
        headers = provider.headers(self.keys.get(name, "")) | dict(self.extra_headers)
        return JsonClient(
            provider.label, provider.url or self.custom_url, headers, self.send, self.max_retries
        )


def describe(model_id: str) -> ModelInfo:
    if model_id == QuotingModel.id:
        return ModelInfo(id=model_id, name=QuotingModel.label, provider="Offline")
    provider, name = _split(model_id)
    label = PROVIDERS[provider].models.get(name, name)
    return ModelInfo(id=model_id, name=label, provider=PROVIDERS[provider].label)


def choose_models(wanted: str, access: Access) -> list[LanguageModel]:
    """Build the models to offer. The first one is the default.

    `wanted` is a comma-separated list of ids. If it's empty, offer every model in the
    catalogue that there is a key for.
    """
    ids = [model_id.strip() for model_id in wanted.split(",") if model_id.strip()]
    if not ids:
        ids = [
            f"{name}/{model}"
            for name, provider in PROVIDERS.items()
            if access.can_use(name)
            for model in provider.models
        ]
    return [build_model(model_id, access) for model_id in dict.fromkeys(ids)]


def build_model(model_id: str, access: Access) -> LanguageModel:
    if model_id == QuotingModel.id:
        return QuotingModel()
    name, _ = _split(model_id)
    _check_access(name, model_id, access)
    provider = PROVIDERS[name]
    effort = access.effort if provider.takes_effort else ""
    return provider.kind(model_id, provider.label, access.client(name), effort)


def choose_embedder(wanted: str, access: Access) -> Embedder | None:
    """Build the embedding model, or return None to search by keyword only."""
    if wanted == "none":
        return None
    if not wanted:
        ready = [n for n, p in PROVIDERS.items() if p.embedding_model and access.can_use(n)]
        if not ready:
            return None
        wanted = f"{ready[0]}/{PROVIDERS[ready[0]].embedding_model}"
    name, _ = _split(wanted)
    _check_access(name, wanted, access)
    return RemoteEmbedder(wanted, PROVIDERS[name].label, access.client(name))


def _split(model_id: str) -> tuple[str, str]:
    provider, _, name = model_id.partition("/")
    if provider not in PROVIDERS or not name:
        known = ", ".join(f"{provider}/..." for provider in PROVIDERS)
        raise NotConfigured(f"{model_id!r} isn't a model id. Use {known} or {QuotingModel.id}.")
    return provider, name


def _check_access(provider: str, model_id: str, access: Access) -> None:
    if not access.can_use(provider):
        setting = PROVIDERS[provider].setting
        raise NotConfigured(f"{model_id} needs {setting}, which isn't set.")
