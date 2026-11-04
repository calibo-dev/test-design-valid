from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from latest_ai_development.config.settings import (
    get_models_config,
    get_settings,
    normalize_provider_name,
)
from latest_ai_development.secrets_manager import SecretsManager


@dataclass(frozen=True)
class ModelSettings:
    provider: str
    model: str
    temperature: float | None
    top_p: float | None
    max_tokens: int | None
    extra: dict[str, Any] = field(default_factory=dict)


def _resolve_api_key(
    *,
    direct_value: str,
    secret_name: str,
    secrets_manager: SecretsManager,
) -> str | None:
    direct_value = direct_value.strip()
    if direct_value:
        return direct_value

    secret_name = secret_name.strip()
    if secret_name:
        return secrets_manager.get_secret(secret_name)

    return None


def _resolve_required_api_key(
    *,
    direct_value: str,
    secret_name: str,
    secrets_manager: SecretsManager,
) -> str:
    api_key = _resolve_api_key(
        direct_value=direct_value,
        secret_name=secret_name,
        secrets_manager=secrets_manager,
    )
    if not api_key:
        raise ValueError("API key not configured for the selected provider.")
    return api_key


def _resolve_microsoft_foundry_ai_endpoint(endpoint: str) -> dict[str, str]:
    if endpoint.endswith("/anthropic"):
        return {"api_family": "anthropic_messages", "base_url": endpoint}
    if endpoint.endswith("/openai"):
        return {"api_family": "openai_responses","base_url": f"{endpoint}/v1"}
    raise ValueError("MICROSOFT_FOUNDRY_AI_ENDPOINT must end with /anthropic or /openai.")


def _get_provider_section_config(
    providers: dict[str, Any],
    *,
    provider: str,
    section: str,
) -> tuple[str, dict[str, Any]]:
    provider_cfg = providers.get(provider)
    if not isinstance(provider_cfg, dict):
        raise ValueError(f"Provider '{provider}' not configured in models.yaml")

    if section == "primary":
        return provider, provider_cfg

    if section != "fallback":
        raise ValueError(f"Unsupported model settings section '{section}'.")

    fallback_cfg = provider_cfg.get("fallback")
    if not fallback_cfg:
        raise ValueError(f"Provider '{provider}' does not define a fallback model in models.yaml")
    if not isinstance(fallback_cfg, dict):
        raise ValueError(f"Provider '{provider}' fallback must be a mapping in models.yaml")

    fallback_provider = normalize_provider_name(fallback_cfg.get("provider") or provider)
    if "litellm" in {provider, fallback_provider}:
        raise ValueError("LiteLLM does not support fallback models.")
    merged_cfg = dict(fallback_cfg)
    merged_cfg.pop("provider", None)
    return fallback_provider, merged_cfg


def get_model_settings(
    provider_name: str | None = None,
    *,
    section: str = "primary",
    model_name: str | None = None,
    generation_defaults: dict[str, Any] | None = None,
    api_base: str | None = None,
    model_profile: str | None = None,
) -> ModelSettings:
    settings = get_settings()
    models_cfg = get_models_config()
    secrets_manager = SecretsManager()

    provider = normalize_provider_name(
        getattr(settings, "provider", "") or provider_name or models_cfg.get("default_provider")
    )
    providers = models_cfg.get("providers", {})
    resolved_provider, provider_cfg = _get_provider_section_config(
        providers,
        provider=provider,
        section=section,
    )

    if resolved_provider == "litellm" and section == "fallback":
        raise ValueError("LiteLLM does not support model fallback")

    profile_cfg: dict[str, Any] = {}
    if resolved_provider == "litellm":
        profiles = provider_cfg.get("models", {})
        if not isinstance(profiles, dict):
            raise ValueError("LiteLLM models must be a mapping in models.yaml")
        profile_name = (model_profile or model_name or "").strip()
        if profile_name in profiles:
            profile_cfg = profiles[profile_name]
            if not isinstance(profile_cfg, dict):
                raise ValueError(f"LiteLLM model profile '{profile_name}' must be a mapping")

    resolved_model_name = str(
        (
            model_name
            or provider_cfg.get("chat_model")
            or models_cfg.get("default_model")
        )
        if section == "primary"
        else provider_cfg.get("chat_model", "")
    ).strip()
    if not resolved_model_name:
        source = "models.yaml defaults" if section == "primary" else "models.yaml fallback"
        raise ValueError(f"Model name for provider '{resolved_provider}' is missing from {source}")

    if generation_defaults is not None and not isinstance(generation_defaults, dict):
        raise ValueError("generationDefaults must be a mapping when provided")
    profile_defaults = profile_cfg.get("parameters", {})
    if profile_defaults is None:
        profile_defaults = {}
    if not isinstance(profile_defaults, dict):
        raise ValueError("LiteLLM model profile parameters must be a mapping")
    defaults = {**profile_defaults, **(generation_defaults or {})}
    extra: dict[str, Any] = {}
    if resolved_provider != "litellm":
        for source, target in (("presencePenalty", "presence_penalty"),
                               ("frequencyPenalty", "frequency_penalty")):
            if source in defaults:
                extra[target] = defaults[source]
        if defaults.get("responseFormat") is not None:
            extra["response_format"] = defaults["responseFormat"]

    if resolved_provider == "openai":
        api_key = _resolve_required_api_key(
            direct_value=settings.openai_api_key,
            secret_name=settings.openai_api_key_secret,
            secrets_manager=secrets_manager,
        )
        extra["api_key"] = api_key

    elif resolved_provider == "anthropicai":
        api_key = _resolve_required_api_key(
            direct_value=settings.anthropicai_api_key,
            secret_name=settings.anthropicai_api_key_secret,
            secrets_manager=secrets_manager,
        )
        extra["api_key"] = api_key

    elif resolved_provider == "geminiai":
        api_key = _resolve_required_api_key(
            direct_value=settings.geminiai_api_key,
            secret_name=settings.geminiai_api_key_secret,
            secrets_manager=secrets_manager,
        )
        extra["api_key"] = api_key

    elif resolved_provider == "bedrockai":
        bedrock_api_key = _resolve_api_key(
            direct_value=settings.bedrock_ai_api_key,
            secret_name=settings.bedrock_ai_api_key_secret,
            secrets_manager=secrets_manager,
        )
        region_name = os.getenv("AWS_REGION_NAME", "").strip()
        if not bedrock_api_key:
            raise ValueError(
                "BedrockAI API key not found. "
                "Set BEDROCK_AI_API_KEY or BEDROCK_AI_API_KEY_SECRET."
            )
        if not region_name:
            raise ValueError(
                "AWS_REGION_NAME is required for the BEDROCKAI provider. "
                "Configure a region where Amazon Bedrock is available."
            )
        extra["api_key"] = bedrock_api_key
        extra["region_name"] = region_name

    elif resolved_provider == "microsoftfoundryai":
        api_key = _resolve_required_api_key(
            direct_value=settings.microsoft_foundry_ai_api_key,
            secret_name=settings.microsoft_foundry_ai_api_key_secret,
            secrets_manager=secrets_manager,
        )
        endpoint = settings.microsoft_foundry_ai_endpoint.strip()
        if not endpoint:
            raise ValueError(
                "MICROSOFT_FOUNDRY_AI_ENDPOINT is required for Microsoft Foundry AI."
            )
        endpoint_settings = _resolve_microsoft_foundry_ai_endpoint(endpoint)
        extra["api_key"] = api_key
        extra["api_family"] = endpoint_settings["api_family"]
        extra["base_url"] = endpoint_settings["base_url"]

    elif resolved_provider == "litellm":
        auth = (
            profile_cfg.get("auth")
            or provider_cfg.get("auth")
            or ""
        )
        resolved_base_url = (
            api_base
            or profile_cfg.get("litellm_api_base")
            or provider_cfg.get("api_base")
            or ""
        )
        if not isinstance(auth, str) or not auth.strip():
            raise ValueError("LiteLLM model requires a non-empty auth secret name.")
        if not isinstance(resolved_base_url, str) or not resolved_base_url.strip():
            raise ValueError("LiteLLM model requires a non-empty litellm_api_base.")
        # auth references an environment variable holding the secret-store name.
        # Preserve profile-first lookup and the same global fallbacks as CrewAI.
        generic_secret = getattr(settings, "api_key_secret", None)
        secret_name = (
            os.getenv(auth.strip(), "")
            or (generic_secret if generic_secret is not None else settings.litellm_api_key_secret)
        )
        api_key = _resolve_required_api_key(
            direct_value="",
            secret_name=secret_name,
            secrets_manager=secrets_manager,
        )
        extra["api_key"] = api_key
        extra["base_url"] = resolved_base_url.strip()

    elif resolved_provider == "ollama":
        extra["base_url"] = settings.ollama_base_url

    else:
        supported_providers = sorted(providers.keys())
        raise ValueError(
            f"Unsupported provider '{resolved_provider}'. "
            f"Supported providers: {supported_providers}"
        )

    if resolved_provider == "litellm":
        # Profile token limits describe capacity; the gateway owns generation settings.
        return ModelSettings(
            provider=resolved_provider,
            model=resolved_model_name,
            temperature=None,
            top_p=None,
            max_tokens=None,
            extra=extra,
        )

    return ModelSettings(
        provider=resolved_provider,
        model=resolved_model_name,
        temperature=float(defaults.get("temperature", provider_cfg.get("temperature", 0.3))),
        top_p=float(defaults.get("topP", provider_cfg.get("top_p", 1.0))),
        max_tokens=int(defaults.get("maxOutputTokens", provider_cfg.get("max_tokens", 2000))),
        extra=extra,
    )


def get_agent_model_settings(
    agent_config: dict[str, Any],
) -> tuple[ModelSettings, list[ModelSettings]]:
    """Apply approved per-agent overrides over the configured provider defaults."""
    model_config = agent_config.get("model")
    if isinstance(model_config, dict):
        primary_config = model_config.get("primary")
        if not isinstance(primary_config, dict):
            raise ValueError("Agent model.primary must be a mapping")
        if (not isinstance(primary_config.get("modelId"), str)
                or not primary_config["modelId"].strip()):
            raise ValueError("Agent model.primary.modelId is required")
    else:
        # Existing starter agents use scalar provider/model settings.
        primary_config = agent_config
        model_config = agent_config
    primary = get_model_settings(
        primary_config.get("provider"),
        model_name=primary_config.get("modelId", primary_config.get("model")),
        generation_defaults=primary_config.get("generationDefaults"),
        api_base=primary_config.get("api_base") or primary_config.get("litellm_api_base"),
        model_profile=primary_config.get("litellm_model_profile")
        or primary_config.get("profileName"),
    )
    if "fallback" not in model_config:
        return primary, get_fallback_model_settings(primary.provider)
    fallback = model_config["fallback"]
    if fallback is None:
        return primary, []
    if not isinstance(fallback, dict):
        raise ValueError("Agent fallback must be a mapping or null")
    fallback_provider = normalize_provider_name(fallback.get("provider") or primary.provider)
    if "litellm" in {primary.provider, fallback_provider}:
        raise ValueError("LiteLLM does not support fallback models.")
    fallback_model = fallback.get("modelId", fallback.get("model"))
    if not isinstance(fallback_model, str) or not fallback_model.strip():
        raise ValueError("Agent model.fallback.modelId is required")
    return primary, [get_model_settings(
        fallback.get("provider") or primary.provider,
        model_name=fallback_model,
        generation_defaults=fallback.get("generationDefaults"),
        api_base=fallback.get("api_base") or fallback.get("litellm_api_base"),
        model_profile=fallback.get("litellm_model_profile") or fallback.get("profileName"),
    )]


def get_fallback_model_settings(provider_name: str) -> list[ModelSettings]:
    models_cfg = get_models_config()
    provider = normalize_provider_name(provider_name)
    providers = models_cfg.get("providers", {})
    provider_cfg = providers.get(provider)

    if not isinstance(provider_cfg, dict):
        raise ValueError(f"Provider '{provider}' not configured in models.yaml")

    if not provider_cfg.get("fallback"):
        return []

    return [get_model_settings(provider, section="fallback")]
