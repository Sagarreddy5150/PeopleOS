"""Server-side LLM settings. API keys remain in the backend environment."""
import os
from .db import row, connect, now


def get_llm_config():
    provider_setting = row("SELECT value FROM app_settings WHERE key='llm_provider'")
    provider = (provider_setting["value"] if provider_setting else os.getenv("LLM_PROVIDER", "openai")).lower()
    if provider not in {"openai", "gemini", "ollama", "policy-only"}:
        provider = "ollama"
    env_model = (os.getenv("OPENAI_MODEL", "gpt-4o-mini") if provider == "openai" else
                 os.getenv("GEMINI_MODEL", "gemini-2.0-flash") if provider == "gemini" else
                 os.getenv("OLLAMA_CHAT_MODEL", "qwen3:8b") if provider == "ollama" else "")
    model_setting = row("SELECT value FROM app_settings WHERE key='llm_model'")
    model = model_setting["value"] if model_setting else env_model
    temp_setting = row("SELECT value FROM app_settings WHERE key='llm_temperature'")
    try:
        temperature = float(temp_setting["value"] if temp_setting else os.getenv("LLM_TEMPERATURE", "0"))
    except ValueError:
        temperature = 0.0
    temperature = min(2.0, max(0.0, temperature))
    key = os.getenv("OPENAI_API_KEY" if provider == "openai" else "GEMINI_API_KEY", "") if provider in {"openai", "gemini"} else None
    configured = bool(key) if provider in {"openai", "gemini"} else bool(model)
    settings = _extra_settings()
    return {"provider": provider, "model": model, "temperature": temperature, "configured": configured,
            **settings}


def _extra_settings():
    values = {}
    for key, env, default, cast in (
        ("ollama_base_url", "OLLAMA_BASE_URL", "http://127.0.0.1:11434", str),
        ("embedding_model", "OLLAMA_EMBEDDING_MODEL", "nomic-embed-text", str),
        ("max_output_tokens", "LLM_MAX_OUTPUT_TOKENS", "700", int),
        ("retrieval_top_k", "RETRIEVAL_TOP_K", "4", int),
        ("similarity_threshold", "SEMANTIC_MIN_RELEVANCE", "0.28", float),
    ):
        saved = row("SELECT value FROM app_settings WHERE key=?", (key,))
        raw = saved["value"] if saved else os.getenv(env, default)
        try:
            values[key] = cast(raw)
        except (ValueError, TypeError):
            values[key] = cast(default)
    return values


def save_llm_config(provider: str, model: str, temperature: float, **extra):
    values = {"llm_provider": provider, "llm_model": model, "llm_temperature": str(temperature)}
    allowed = {"ollama_base_url", "embedding_provider", "embedding_model", "max_output_tokens", "retrieval_top_k", "similarity_threshold"}
    values.update({k: str(v) for k, v in extra.items() if k in allowed and v is not None})
    with connect() as con:
        for key, value in values.items():
            con.execute("INSERT INTO app_settings(key,value,updated_at) VALUES(?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at", (key, value, now()))


def check_provider_health():
    import json
    import urllib.error
    import urllib.request
    config = get_llm_config()
    if config["provider"] == "policy-only":
        return {**config,"reachable":False,"message":"Policy-only mode is selected; no generation provider is configured."}
    if config["provider"] == "ollama":
        from .ollama_client import health
        result = health(config["model"], config["embedding_model"])
        return {**config, **result, "configured": bool(config["model"]),
                "message": ("Ollama and both selected models are available." if result["reachable"] and result["chat_model_available"] and result["embedding_model_available"] else
                            "Ollama is reachable, but a selected model is missing." if result["reachable"] else
                            "Ollama is unavailable. Start the local Ollama service and retry.")}
    if not config["configured"]:
        return {**config, "reachable": False, "message": "Configure the selected provider API key in the server environment."}
    if config["provider"] == "openai":
        request = urllib.request.Request("https://api.openai.com/v1/models", headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
    else:
        request = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/models?key=" + os.environ["GEMINI_API_KEY"])
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            payload = json.loads(response.read())
        return {**config, "reachable": True, "message": "Provider API responded successfully."}
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return {**config, "reachable": False, "message": f"Provider health check failed ({type(exc).__name__})."}
