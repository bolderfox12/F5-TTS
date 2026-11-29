"""Run Qwen3-TTS Base (zero-shot voice cloning) in its own isolated Python environment."""

import atexit
import gc
import json
import logging
import os
import queue
import select
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from textwrap import wrap

MODEL_06B_ID = "qwen3-tts-0.6b-base"
MODEL_17B_ID = "qwen3-tts-1.7b-base"
MODEL_IDS = (MODEL_06B_ID, MODEL_17B_ID)
MODEL_REPOS = {
    MODEL_06B_ID: "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    MODEL_17B_ID: "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
}
MODEL_NAMES = {
    MODEL_06B_ID: "Qwen3-TTS 0.6B Base",
    MODEL_17B_ID: "Qwen3-TTS 1.7B Base",
}
LANGUAGES = {
    "pt": "Portuguese",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "zh": "Chinese",
}


def runtime_dir(workspace):
    return Path(workspace) / "qwen3-tts"


def qwen_python(workspace):
    return runtime_dir(workspace) / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def installed(workspace):
    return qwen_python(workspace).is_file() and (runtime_dir(workspace) / ".ready").is_file()


def _run_install_command(command, cancel_event=None):
    from f5_tts.studio.chatterbox_backend import SynthesisCancelled

    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        while True:
            if cancel_event is not None and cancel_event.is_set():
                process.kill()
                process.communicate()
                raise SynthesisCancelled
            try:
                output, _ = process.communicate(timeout=0.25)
                if process.returncode:
                    detail = (output or "").strip().splitlines()
                    raise ValueError((detail[-1] if detail else "falha sem detalhes")[:500])
                return
            except subprocess.TimeoutExpired:
                continue
    except FileNotFoundError as error:
        raise ValueError("Instale o uv para preparar o ambiente isolado do Qwen3-TTS.") from error


def _has_nvidia_gpu():
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        return subprocess.run([smi], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def install(workspace, report=None, cancel_event=None):
    uv = shutil.which("uv")
    if not uv:
        raise ValueError("Instale o uv para preparar o ambiente isolado do Qwen3-TTS.")
    root = runtime_dir(workspace)
    root.mkdir(parents=True, exist_ok=True)
    python = qwen_python(workspace)
    if not python.exists():
        if report:
            report("Criando ambiente Python 3.12 isolado para Qwen3-TTS…")
        _run_install_command([uv, "venv", "--python", "3.12", "--managed-python", str(root / ".venv")], cancel_event)
    backend = "auto" if _has_nvidia_gpu() else "cpu"
    if report:
        report("Instalando PyTorch e qwen-tts no ambiente isolado (primeira vez)…")
    _run_install_command(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            f"--torch-backend={backend}",
            "torch",
            "torchaudio",
            "soundfile",
            "qwen-tts",
        ],
        cancel_event,
    )
    try:
        _run_install_command(
            [uv, "pip", "install", "--python", str(python), "--no-deps", "faster-qwen3-tts"],
            cancel_event,
        )
    except ValueError:
        logging.getLogger(__name__).warning("faster-qwen3-tts optional install failed; using standard qwen-tts.")
    (root / ".ready").touch()
    return python


def synthesize(
    python,
    text,
    reference,
    transcript,
    language,
    device,
    output,
    *,
    model_id=MODEL_06B_ID,
    x_vector_only=False,
    offline=False,
    cancel_event=None,
    on_status=None,
    on_log=None,
):
    synthesize_cast(
        python,
        [(reference, transcript or "", [(text, output)])],
        language,
        device,
        model_id=model_id,
        x_vector_only=x_vector_only,
        offline=offline,
        cancel_event=cancel_event,
        on_status=on_status,
        on_log=on_log,
    )


def synthesize_cast(
    python,
    cast,
    language,
    device,
    *,
    model_id=MODEL_06B_ID,
    x_vector_only=False,
    offline=False,
    cancel_event=None,
    on_progress=None,
    on_status=None,
    on_log=None,
):
    if model_id not in MODEL_REPOS:
        raise ValueError("Escolha um modelo Qwen3-TTS Base disponível.")
    if language not in LANGUAGES:
        raise ValueError("Escolha um idioma compatível com o Qwen3-TTS.")
    payload = {
        "repo_id": MODEL_REPOS[model_id],
        "language": LANGUAGES[language],
        "device": device,
        "x_vector_only": bool(x_vector_only),
        "offline": bool(offline),
        "cast": [
            {
                "reference": str(reference),
                "ref_text": (ref_text or "").strip(),
                "segments": [(text, str(path)) for text, path in segments],
            }
            for reference, ref_text, segments in cast
        ],
    }
    paths = [Path(path) for actor in payload["cast"] for _, path in actor["segments"]]

    def report():
        on_progress(sum(path.is_file() for path in paths))

    _run(
        python,
        payload,
        offline=offline,
        cancel_event=cancel_event,
        on_poll=report if on_progress else None,
        on_status=on_status,
        on_log=on_log,
    )


_WORKER_LOCK = threading.Lock()
_WORKER_STATE = None
IDLE_TIMEOUT_SECONDS = 300
FAST_MAX_SEQ_LEN = 768


def _stop_worker_unlocked():
    global _WORKER_STATE
    state = _WORKER_STATE
    _WORKER_STATE = None
    if state is None:
        return
    process = state["process"]
    try:
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
    except OSError:
        pass
    try:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
    except OSError:
        pass


def release_worker():
    """Stop any warm persistent Qwen3-TTS worker and free GPU VRAM."""
    with _WORKER_LOCK:
        _stop_worker_unlocked()


atexit.register(release_worker)


def _get_or_start_worker(python, offline):
    global _WORKER_STATE
    key = (str(python), bool(offline))
    if _WORKER_STATE is not None:
        process = _WORKER_STATE["process"]
        if process.poll() is None and _WORKER_STATE["key"] == key:
            return _WORKER_STATE
        _stop_worker_unlocked()

    env = dict(os.environ)
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    events = queue.Queue()
    stderr_lines = []

    def read_stdout(stream):
        for line in stream:
            events.put(line)
        events.put(None)

    def read_stderr(stream):
        for line in stream:
            stderr_lines.append(line.rstrip())
            if len(stderr_lines) > 80:
                del stderr_lines[:-80]

    process = subprocess.Popen(
        [str(python), "-I", str(Path(__file__).resolve()), "--daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    threading.Thread(target=read_stdout, args=(process.stdout,), daemon=True).start()
    threading.Thread(target=read_stderr, args=(process.stderr,), daemon=True).start()
    _WORKER_STATE = {
        "key": key,
        "process": process,
        "events": events,
        "stderr": stderr_lines,
    }
    return _WORKER_STATE


def _run(python, payload, *, offline=False, cancel_event=None, on_poll=None, on_status=None, on_log=None):
    from f5_tts.studio.chatterbox_backend import SynthesisCancelled

    started = time.monotonic()
    last_heartbeat = 0
    last_worker_percent = 0

    with _WORKER_LOCK:
        state = _get_or_start_worker(python, offline)
        process = state["process"]
        events = state["events"]
        stderr_lines = state["stderr"]
        stderr_lines.clear()
        try:
            process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            process.stdin.flush()
        except OSError:
            _stop_worker_unlocked()
            state = _get_or_start_worker(python, offline)
            process = state["process"]
            events = state["events"]
            stderr_lines = state["stderr"]
            process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            process.stdin.flush()

        worker_error = None
        completed = False
        while True:
            if cancel_event is not None and cancel_event.is_set():
                _stop_worker_unlocked()
                raise SynthesisCancelled
            try:
                line = events.get(timeout=0.25)
            except queue.Empty:
                elapsed = int(time.monotonic() - started)
                heartbeat = elapsed // 10
                if on_status and heartbeat > last_heartbeat and last_worker_percent < 95:
                    last_heartbeat = heartbeat
                    on_status(
                        max(45, last_worker_percent),
                        f"Inferência Qwen3-TTS em andamento há {elapsed}s; aguardando a fala…",
                    )
                if on_poll:
                    on_poll()
                if process.poll() is not None:
                    break
                continue
            if line is None:
                break
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("done"):
                completed = True
                break
            if event.get("error"):
                worker_error = str(event["error"])
                break
            if on_status and "percent" in event and "message" in event:
                last_worker_percent = int(event["percent"])
                on_status(int(event["percent"]), str(event["message"]))
            if on_log and event.get("log"):
                on_log(str(event["log"]))
            if on_poll:
                on_poll()

        if worker_error or not completed:
            stderr = "\n".join(stderr_lines)
            logging.getLogger(__name__).error("Qwen3-TTS failed: %s\n%s", worker_error or "worker exited", stderr)
            if not completed and process.poll() is not None:
                _stop_worker_unlocked()
            detail = worker_error or (
                [line.strip() for line in stderr_lines if line.strip()][-1]
                if any(line.strip() for line in stderr_lines)
                else ""
            )
            message = "O Qwen3-TTS falhou. Confira a instalação, o dispositivo e o log do Studio."
            if detail:
                message = f"{message} ({detail[:240]})"
            raise RuntimeError(message)
    if on_poll:
        on_poll()


def _emit(percent, message):
    print(json.dumps({"percent": percent, "message": message}, ensure_ascii=False), flush=True)


def _emit_log(message):
    print(json.dumps({"log": message}, ensure_ascii=False), flush=True)


def _max_tokens_for_text(text):
    # Qwen3-TTS 12 Hz codec produces 12 tokens/sec. Bound max_new_tokens generously
    # (~6 chars/sec) and within FAST_MAX_SEQ_LEN so CUDA graphs stay fast and safe.
    estimated_seconds = max(4.0, len(text or "") / 6.0)
    return min(512, max(96, int(estimated_seconds * 12) + 48))


def _resolve_model_dir(repo_id, *, offline=False):
    from huggingface_hub import snapshot_download

    try:
        model_dir = snapshot_download(repo_id, local_files_only=True)
        _emit_log(f"Pesos encontrados no cache local: {repo_id}.")
        return model_dir
    except Exception:
        if offline:
            raise
    _emit_log(f"Baixando pesos do modelo {repo_id} do Hugging Face.")
    _emit(15, "Baixando pesos do Qwen3-TTS do Hugging Face (primeira vez)…")
    model_dir = snapshot_download(repo_id)
    _emit_log("Download dos pesos concluído.")
    return model_dir


def _patch_static_layer_compat():
    """Bridge transformers 4.57 StaticLayer.lazy_initialization(k) with faster-qwen3-tts (k, v)."""
    try:
        import inspect
        from transformers.cache_utils import StaticLayer

        original = StaticLayer.lazy_initialization
        if len(inspect.signature(original).parameters) == 2:

            def _compat(self, key_states, value_states=None):
                return original(self, key_states)

            StaticLayer.lazy_initialization = _compat
    except Exception:
        pass


def _load_model(repo_id, device, *, offline=False):
    import torch

    local_dir = _resolve_model_dir(repo_id, offline=offline)
    _emit_log(f"Carregando modelo Qwen3-TTS em {device}.")
    _emit(25, "Carregando Qwen3-TTS na memória…")
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif device == "cuda":
        device = "cuda:0"
    use_cuda = device.startswith("cuda")
    dtype = torch.bfloat16 if use_cuda else torch.float32
    if use_cuda:
        try:
            _patch_static_layer_compat()
            from faster_qwen3_tts import FasterQwen3TTS

            torch.set_float32_matmul_precision("high")
            model = FasterQwen3TTS.from_pretrained(
                local_dir, device="cuda", dtype=dtype, max_seq_len=FAST_MAX_SEQ_LEN
            )
            _emit_log(f"Modelo carregado com aceleração CUDA Graph (faster-qwen3-tts, seq={FAST_MAX_SEQ_LEN}).")
            return model, True
        except Exception as error:
            _emit_log(f"CUDA Graph indisponível ({error}); usando motor padrão Qwen3-TTS.")

    from qwen_tts import Qwen3TTSModel

    common = {"device_map": device}
    attempts = [
        {"dtype": dtype, "attn_implementation": "sdpa"},
        {"dtype": dtype},
        {"torch_dtype": dtype, "attn_implementation": "sdpa"},
        {"torch_dtype": dtype},
    ]
    last_error = None
    for options in attempts:
        try:
            model = Qwen3TTSModel.from_pretrained(local_dir, **common, **options)
            _emit_log("Modelo carregado; iniciando preparo da voz de referência.")
            return model, False
        except TypeError as error:
            last_error = error
            continue
        except ValueError as error:
            if "attn_implementation" in str(error).lower() or "sdpa" in str(error).lower():
                last_error = error
                continue
            raise
    if last_error is not None:
        raise last_error
    return Qwen3TTSModel.from_pretrained(local_dir, **common), False


def _process_request(request, loaded):
    import numpy as np
    import soundfile as sf
    import torch

    _emit_log(
        f"Pedido recebido: {sum(len(actor['segments']) for actor in request['cast'])} fala(s), "
        f"idioma {request['language']}, modelo {request['repo_id']}."
    )
    model_key = (request["repo_id"], request["device"], bool(request.get("offline")))
    if loaded.get("key") != model_key:
        if loaded.get("model") is not None:
            loaded["model"] = None
            loaded["key"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        model, is_faster = _load_model(*model_key[:2], offline=model_key[2])
        loaded["key"] = model_key
        loaded["model"] = model
        loaded["is_faster"] = is_faster
    else:
        model = loaded["model"]
        is_faster = loaded["is_faster"]
        _emit(32, "Reutilizando Qwen3-TTS já aquecido na GPU…")
        _emit_log("Reutilizando modelo e CUDA Graphs já aquecidos na GPU.")

    language = request["language"]
    x_vector_only = bool(request.get("x_vector_only"))
    total_segments = max(1, sum(len(actor["segments"]) for actor in request["cast"]))
    completed = 0

    for actor in request["cast"]:
        _emit(38, "Preparando referência de voz no Qwen3-TTS…")
        ref_text = (actor.get("ref_text") or "").strip()
        use_xvec = x_vector_only or not ref_text
        prompt = None
        if not is_faster:
            _emit_log("Codificando a referência de voz para manter a identidade do personagem.")
            if use_xvec:
                prompt = model.create_voice_clone_prompt(
                    ref_audio=actor["reference"],
                    x_vector_only_mode=True,
                )
            else:
                prompt = model.create_voice_clone_prompt(
                    ref_audio=actor["reference"],
                    ref_text=ref_text,
                    x_vector_only_mode=False,
                )
            _emit_log("Referência de voz pronta.")
        else:
            _emit_log(
                "Usando aceleração CUDA Graph com referência "
                + ("somente timbre (x-vector)." if use_xvec else "completa (ICL).")
            )
        for text, path in actor["segments"]:
            percent = 45 + round(50 * completed / total_segments)
            _emit(percent, f"Sintetizando fala {completed + 1} de {total_segments} com Qwen3-TTS…")
            target = Path(path)
            draft = target.with_name(target.name + ".part")
            parts = wrap(" ".join(text.split()), width=280, break_on_hyphens=False) or [text.strip()]
            chunks = []
            sample_rate = None
            for part in parts:
                max_new_tokens = _max_tokens_for_text(part)
                _emit_log(
                    f"Gerando parte {len(chunks) + 1} de {len(parts)} da fala {completed + 1}; "
                    f"{len(part)} caracteres, limite de {max_new_tokens} tokens."
                )
                started = time.monotonic()
                if is_faster:
                    wavs, sr = model.generate_voice_clone(
                        text=part,
                        language=language,
                        ref_audio=actor["reference"],
                        ref_text="" if use_xvec else ref_text,
                        xvec_only=use_xvec,
                        non_streaming_mode=True,
                        max_new_tokens=max_new_tokens,
                    )
                else:
                    wavs, sr = model.generate_voice_clone(
                        text=part,
                        language=language,
                        voice_clone_prompt=prompt,
                        non_streaming_mode=True,
                        max_new_tokens=max_new_tokens,
                    )
                sample_rate = int(sr)
                wave = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
                chunks.append(wave)
                _emit_log(
                    f"Parte sintetizada: {len(wave) / sample_rate:.1f}s de áudio em "
                    f"{time.monotonic() - started:.1f}s."
                )
            combined = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
            sf.write(draft, combined, sample_rate, format="WAV", subtype="FLOAT")
            draft.replace(target)
            _emit_log(f"Fala {completed + 1} salva no arquivo de trabalho.")
            completed += 1
    _emit(96, "Áudio sintetizado pelo Qwen3-TTS.")


def main():
    daemon = "--daemon" in sys.argv[1:]
    loaded = {}
    if not daemon:
        request = json.load(sys.stdin)
        _process_request(request, loaded)
        return

    while True:
        if os.name != "nt":
            ready, _, _ = select.select([sys.stdin], [], [], IDLE_TIMEOUT_SECONDS)
            if not ready:
                break
        line = sys.stdin.readline()
        if not line:
            break
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            _process_request(request, loaded)
            print(json.dumps({"done": True}), flush=True)
        except Exception as error:
            print(json.dumps({"error": str(error)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
