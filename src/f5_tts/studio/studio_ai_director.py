"""Unified Local (Ollama) + Cloud (Gemini / OpenAI GPT / Claude) AI Director for Studio V2."""

import json
import re
import threading
import time
from pathlib import Path

from f5_tts.studio.i18n import INTERFACE_LANGUAGES
from f5_tts.studio.montage_page import EDITOR_PATH
from f5_tts.studio.script_review import local_review_models, preferred_review_model, request_text


_OLLAMA_CACHE_LOCK = threading.Lock()
_OLLAMA_CACHE = {"models": [], "expires": 0.0}
_OLLAMA_CACHE_TTL = 15.0
_MAX_MESSAGE_CHARS = 12_000
_MAX_AUDIO_ACTION_CHARS = 4_000
_MODEL_ID_RE = re.compile(r"[A-Za-z0-9._:/-]{1,120}")


PROVIDER_LABELS = {
    "ollama": "Ollama (IA Local)",
    "gemini": "Google Gemini",
    "openai": "OpenAI (GPT)",
    "anthropic": "Anthropic (Claude)",
}

MODEL_PRESETS = {
    "ollama": [],
    "gemini": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-3.5-flash-lite", "gemini-3.5-flash"],
    "openai": ["gpt-4.1-mini", "gpt-4.1", "gpt-4o-mini", "gpt-5.6-sol"],
    "anthropic": ["claude-sonnet-4-5", "claude-haiku-4-5", "claude-haiku-5-5"],
}

API_KEY_URLS = {
    "gemini": "https://aistudio.google.com/apikey",
    "openai": "https://platform.openai.com/api-keys",
    "anthropic": "https://console.anthropic.com/settings/keys",
}

STUDIO_ROUTES = {
    "/": "Painel inicial",
    "/hub": "Painel inicial",
    "/create": "Criar áudio",
    "/revoice": "Regravar voz",
    "/stories": "Histórias e elenco",
    "/projects": "Projetos de narração",
    "/video-dubbing": "Dublagem por IA",
    "/video-dubbing-human": "Dublagem humana (ADR)",
    EDITOR_PATH: "Editor de vídeo",
    "/youtube-studio": "Estúdio YouTube",
    "/transcription": "Transcrição e legendas",
    "/audio-cleanup": "Separar voz e fundo",
    "/audio-tools": "Ferramentas de áudio",
    "/voices": "Minhas vozes",
    "/models": "Meus modelos",
    "/training": "Treinar voz",
    "/music-library": "Músicas de fundo",
    "/files": "Biblioteca de arquivos",
    "/history": "Histórico",
    "/settings": "Configurações",
}


def _prefs_path(service):
    return Path(service.home) / "ai-director-v2.json"


def load_director_prefs(service):
    path = _prefs_path(service)
    defaults = {
        "provider": "ollama",
        "models": {
            "ollama": "",
            "gemini": preferred_review_model("gemini") or "gemini-2.5-flash",
            "openai": preferred_review_model("openai") or "gpt-4.1-mini",
            "anthropic": preferred_review_model("anthropic") or "claude-sonnet-4-5",
        },
    }
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            if saved.get("provider") in PROVIDER_LABELS:
                defaults["provider"] = saved["provider"]
            if isinstance(saved.get("models"), dict):
                defaults["models"].update({k: str(v) for k, v in saved["models"].items() if k in PROVIDER_LABELS})
    except (OSError, json.JSONDecodeError):
        pass
    return defaults


def save_director_prefs(service, provider, model):
    prefs = load_director_prefs(service)
    if provider in PROVIDER_LABELS:
        prefs["provider"] = provider
        if model is not None:
            cleaned = str(model).strip()
            if cleaned and not _MODEL_ID_RE.fullmatch(cleaned):
                raise ValueError("Informe um identificador de modelo válido.")
            prefs["models"][provider] = cleaned
    service._write_json(_prefs_path(service), prefs, private=True)
    return prefs


def clear_review_key(service, provider):
    if provider not in API_KEY_URLS:
        return
    with service._storage:
        keys = service._review_keys()
        if provider in keys:
            del keys[provider]
            service._write_json(service.home / "review-credentials.json", keys, private=True)


def list_ollama_models(*, force=False):
    now = time.monotonic()
    if not force:
        with _OLLAMA_CACHE_LOCK:
            if now < _OLLAMA_CACHE["expires"]:
                return list(_OLLAMA_CACHE["models"])
    try:
        models = list(local_review_models())
    except ValueError:
        models = []
    with _OLLAMA_CACHE_LOCK:
        _OLLAMA_CACHE["models"] = models
        _OLLAMA_CACHE["expires"] = time.monotonic() + _OLLAMA_CACHE_TTL
    return list(models)


def provider_status(service, *, force_ollama=False):
    ollama_models = list_ollama_models(force=force_ollama)
    return {
        "ollama": {"ready": bool(ollama_models), "models": ollama_models},
        "gemini": {"ready": service.review_key_active("gemini"), "models": MODEL_PRESETS["gemini"]},
        "openai": {"ready": service.review_key_active("openai"), "models": MODEL_PRESETS["openai"]},
        "anthropic": {"ready": service.review_key_active("anthropic"), "models": MODEL_PRESETS["anthropic"]},
    }


def _studio_context_summary(service):
    data = service.read()
    voices = [v["name"] for v in data.get("voices", [])][:12]
    models = list(service.model_choices().values())[:12]
    settings = data.get("settings", {})
    routes_str = ", ".join(f"{route} ({label})" for route, label in STUDIO_ROUTES.items())
    return (
        f"Idioma atual da interface: {service.interface_language()}.\n"
        f"Configurações atuais F5-TTS: device={settings.get('device')}, steps={settings.get('steps', 32)}, speed={settings.get('speed', 1.0)}.\n"
        f"Vozes salvas: {', '.join(voices) if voices else 'nenhuma ainda'}.\n"
        f"Modelos de voz disponíveis: {', '.join(models)}.\n"
        f"Rotas do Studio: {routes_str}."
    )


def _system_prompt(service, mode):
    ctx = _studio_context_summary(service)
    if mode == "audio":
        return (
            "Você é o Diretor de Voz do F5 Studio. O usuário quer um texto pronto para ser narrado imediatamente em voz alta.\n"
            "Regras:\n"
            "- Responda APENAS com o texto final falado, natural, expressivo e bem pontuado para síntese de voz.\n"
            "- Sem explicações, sem títulos, sem Markdown, sem asteriscos, sem rubricas entre colchetes.\n"
            "- Mantenha o idioma pedido pelo usuário (padrão: português do Brasil).\n"
            f"Contexto do Studio:\n{ctx}"
        )
    if mode == "script":
        return (
            "Você é o Roteirista Criativo do F5 Studio (especializado em narrações, YouTube e histórias com múltiplos personagens).\n"
            "Escreva roteiros envolventes, naturais para leitura em voz alta, com pausas claras.\n"
            "Se o usuário pedir diálogo com personagens, formate cada fala como 'Personagem: fala'.\n"
            f"Contexto do Studio:\n{ctx}"
        )
    if mode == "dubbing":
        return (
            "Você é o Diretor de Dublagem do F5 Studio. Ajude o usuário a adaptar traduções, ajustar ritmo/sincronia labial, "
            "naturalidade e emoção para dublagem com IA ou ADR humano.\n"
            "Seja direto e entregue falas prontas para dublar.\n"
            f"Contexto do Studio:\n{ctx}"
        )
    return (
        "Você é o Assistente Diretor de IA integrado ao painel central do F5 Studio.\n"
        "Você pode conversar, criar roteiros e também controlar o Studio retornando uma ação opcional no final da resposta.\n"
        "Quando o usuário pedir para abrir uma tela, mudar passos/idioma ou gerar um áudio, inclua EXATAMENTE UM bloco JSON no final no formato:\n"
        "```studio_action\n"
        "{\"type\": \"navigate\", \"route\": \"/video-dubbing\", \"label\": \"Abrir Dublagem por IA\"}\n"
        "```\n"
        "Ações suportadas:\n"
        "- {\"type\": \"navigate\", \"route\": \"<uma das rotas do Studio>\", \"label\": \"<texto curto do botão>\"}\n"
        "- {\"type\": \"generate_audio\", \"text\": \"<texto limpo pronto para narrar>\", \"label\": \"Gerar áudio agora\"}\n"
        "- {\"type\": \"set_steps\", \"steps\": 16|32|48, \"label\": \"Aplicar etapas\"}\n"
        "- {\"type\": \"set_language\", \"locale\": \"pt-BR\"|\"en-US\"|\"es\"|\"fr\"|\"de\"|\"zh-CN\"|\"ja\", \"label\": \"Alterar idioma\"}\n"
        "Se não houver ação a executar, responda normalmente sem bloco JSON. Seja claro, conciso e útil.\n"
        f"Contexto do Studio:\n{ctx}"
    )


_ACTION_RE = re.compile(r"```studio_action\s*(\{.*?\})\s*```", re.DOTALL)


def _sanitize_label(raw, fallback):
    clean = re.sub(r"[\x00-\x1f\x7f]+", " ", str(raw or "")).strip()
    return clean[:80] if clean else fallback


def parse_director_response(raw_text, mode):
    text = (raw_text or "").strip()
    action = None
    match = _ACTION_RE.search(text)
    if match:
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                kind = parsed.get("type")
                if kind == "navigate" and parsed.get("route") in STUDIO_ROUTES:
                    action = {
                        "type": "navigate",
                        "route": parsed["route"],
                        "label": _sanitize_label(parsed.get("label"), STUDIO_ROUTES[parsed["route"]]),
                    }
                elif kind == "generate_audio" and isinstance(parsed.get("text"), str):
                    spoken = parsed["text"].strip()
                    if spoken and len(spoken) <= _MAX_AUDIO_ACTION_CHARS:
                        action = {
                            "type": "generate_audio",
                            "text": spoken,
                            "label": _sanitize_label(parsed.get("label"), "Gerar áudio"),
                        }
                elif (
                    kind == "set_steps"
                    and isinstance(parsed.get("steps"), int)
                    and not isinstance(parsed.get("steps"), bool)
                    and parsed["steps"] in (16, 32, 48)
                ):
                    action = {
                        "type": "set_steps",
                        "steps": parsed["steps"],
                        "label": _sanitize_label(parsed.get("label"), f"Aplicar {parsed['steps']} etapas"),
                    }
                elif kind == "set_language" and parsed.get("locale") in INTERFACE_LANGUAGES:
                    action = {
                        "type": "set_language",
                        "locale": parsed["locale"],
                        "label": _sanitize_label(parsed.get("label"), INTERFACE_LANGUAGES[parsed["locale"]]),
                    }
        except json.JSONDecodeError:
            action = None
        text = _ACTION_RE.sub("", text).strip()

    if mode == "audio" and text and action is None and len(text) <= _MAX_AUDIO_ACTION_CHARS:
        action = {"type": "generate_audio", "text": text, "label": "Gerar áudio"}
    return text, action


def ask_director(service, message, *, mode="assistant", provider="ollama", model="", history=None):
    message = (message or "").strip()
    if not message:
        raise ValueError("Digite um comando, roteiro ou pergunta para a IA.")
    if len(message) > _MAX_MESSAGE_CHARS:
        raise ValueError("A mensagem excede o limite de 12.000 caracteres.")
    if provider not in PROVIDER_LABELS:
        raise ValueError("Escolha um provedor de IA válido.")
    if provider != "ollama" and service.read().get("offline", False):
        raise ValueError("O modo offline está ativo. Use o Ollama local ou desative o modo offline em Configurações.")

    chosen_model = (model or "").strip()
    if provider == "ollama":
        installed = list_ollama_models()
        if not installed:
            installed = list_ollama_models(force=True)
        if not installed:
            raise ValueError(
                "Nenhum modelo local encontrado no Ollama. Inicie o Ollama e baixe um modelo (ex.: ollama pull qwen2.5:7b)."
            )
        if not chosen_model or chosen_model not in installed:
            chosen_model = installed[0]
        api_key = ""
    else:
        api_key = service.review_api_key(provider)
        if not api_key:
            raise ValueError(
                f"Chave de API não configurada para {PROVIDER_LABELS[provider]}. Clique em Configurar IA para adicionar."
            )
        if not chosen_model:
            chosen_model = MODEL_PRESETS[provider][0]
        if not _MODEL_ID_RE.fullmatch(chosen_model):
            raise ValueError("Informe um identificador de modelo válido.")

    convo_lines = []
    for role, content in (history or [])[-6:]:
        prefix = "Usuário" if role == "user" else "Assistente"
        convo_lines.append(f"{prefix}: {str(content)[:2000]}")
    convo_lines.append(f"Usuário: {message}")
    user_payload = "\n\n".join(convo_lines)

    raw = request_text(
        user_payload,
        api_key,
        provider,
        chosen_model,
        prompt=_system_prompt(service, mode),
        operation="console IA do Studio",
    )
    reply, action = parse_director_response(raw, mode)
    return {
        "reply": reply,
        "action": action,
        "provider": provider,
        "model": chosen_model,
    }


def test_provider_connection(service, provider, model="", api_key=""):
    if provider == "ollama":
        models = list_ollama_models(force=True)
        if not models:
            raise ValueError("Ollama não respondeu ou não tem modelos locais instalados.")
        chosen = model if model in models else models[0]
        return f"Ollama conectado · {len(models)} modelo(s) local(is) (ativo: {chosen})."
    key = (api_key or service.review_api_key(provider)).strip()
    if not key:
        raise ValueError(f"Informe a chave de API do {PROVIDER_LABELS[provider]} primeiro.")
    chosen = (model or MODEL_PRESETS[provider][0]).strip()
    if not _MODEL_ID_RE.fullmatch(chosen):
        raise ValueError("Informe um identificador de modelo válido.")
    reply = request_text(
        "Responda apenas: OK",
        key,
        provider,
        chosen,
        prompt="Responda exatamente com OK.",
        operation="teste de conexão IA",
    )
    return f"{PROVIDER_LABELS[provider]} conectado ({chosen}) · resposta: {reply.strip()[:24]}"
