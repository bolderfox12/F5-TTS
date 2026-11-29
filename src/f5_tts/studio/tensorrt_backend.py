"""Optional client for the project's TensorRT-LLM/Triton F5-TTS runtime."""

import ipaddress
import re
from urllib.parse import quote, urlsplit

import httpx
import numpy as np
import soundfile as sf


SAMPLE_RATE = 24000
_MODEL_NAME_RE = re.compile(r"[A-Za-z0-9._-]{1,100}")
_BLOCKED_HOSTS = {"metadata.google.internal", "metadata.goog", "169.254.169.254", "100.100.100.200"}


def _validate_model_name(model_name):
    name = (model_name or "").strip()
    if not _MODEL_NAME_RE.fullmatch(name) or ".." in name:
        raise ValueError("Informe um nome de modelo Triton válido (letras, números, ponto, traço ou sublinhado).")
    return name


def _base_url(url):
    url = (url or "").strip().rstrip("/")
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme not in ("http", "https")
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Informe o endereço HTTP do servidor Triton (por exemplo, http://localhost:8000).")
    if host in _BLOCKED_HOSTS:
        raise ValueError("Endereço Triton recusado por segurança.")
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        addr = None
    if addr is not None and (addr.is_link_local or addr.is_multicast or addr.is_unspecified):
        raise ValueError("Endereço Triton recusado por segurança.")
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}"


def check_connection(url, model_name="f5_tts", timeout=5):
    """Raise a readable error unless Triton and the configured model are ready."""
    base = _base_url(url)
    safe_model = _validate_model_name(model_name)
    try:
        with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
            response = client.get(f"{base}/v2/health/ready")
            response.raise_for_status()
            response = client.get(f"{base}/v2/models/{quote(safe_model, safe='')}/ready")
            response.raise_for_status()
    except httpx.HTTPError as error:
        raise RuntimeError(
            f"Não foi possível conectar ao Triton ou o modelo {safe_model!r} não está pronto: {error}"
        ) from error
    return True


def synthesize(url, reference_path, reference_text, target_text, destination, model_name="f5_tts", timeout=300):
    """Generate one WAV from a Triton TensorRT-LLM model using its v2 HTTP API."""
    if not reference_text or not reference_text.strip():
        raise ValueError(
            "O TensorRT-LLM precisa da transcrição do áudio de referência. Informe o texto falado na referência."
        )
    if not target_text or not target_text.strip():
        raise ValueError("O texto para sintetizar está vazio.")
    audio, sample_rate = sf.read(reference_path, dtype="float32", always_2d=True)
    waveform = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        target_length = round(len(waveform) * SAMPLE_RATE / sample_rate)
        waveform = np.interp(
            np.linspace(0, max(0, len(waveform) - 1), target_length),
            np.arange(len(waveform)),
            waveform,
        ).astype(np.float32, copy=False)
    if not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("O áudio de referência está vazio ou inválido.")
    data = {
        "inputs": [
            {"name": "reference_wav", "shape": [1, len(waveform)], "datatype": "FP32", "data": [waveform.tolist()]},
            {"name": "reference_wav_len", "shape": [1, 1], "datatype": "INT32", "data": [[len(waveform)]]},
            {"name": "reference_text", "shape": [1, 1], "datatype": "BYTES", "data": [reference_text.strip()]},
            {"name": "target_text", "shape": [1, 1], "datatype": "BYTES", "data": [target_text.strip()]},
        ]
    }
    base = _base_url(url)
    safe_model = _validate_model_name(model_name)
    try:
        with httpx.Client(timeout=timeout, trust_env=False, follow_redirects=False) as client:
            response = client.post(f"{base}/v2/models/{quote(safe_model, safe='')}/infer", json=data)
            response.raise_for_status()
            result = response.json()
    except httpx.HTTPStatusError as error:
        detail = error.response.text[:500]
        raise RuntimeError(f"Triton recusou a síntese ({error.response.status_code}): {detail}") from error
    except (httpx.HTTPError, ValueError) as error:
        raise RuntimeError(f"Falha na comunicação com o TensorRT-LLM: {error}") from error
    try:
        output = next(item for item in result["outputs"] if item.get("name") in ("waveform", "output"))
        generated = np.asarray(output["data"], dtype=np.float32).reshape(-1)
    except (KeyError, StopIteration, TypeError, ValueError) as error:
        raise RuntimeError("O Triton retornou uma resposta sem waveform válida.") from error
    if not generated.size or not np.isfinite(generated).all():
        raise RuntimeError("O TensorRT-LLM retornou áudio vazio ou inválido.")
    sf.write(destination, generated, SAMPLE_RATE, subtype="PCM_16")
    return len(generated) / SAMPLE_RATE
