"""Isolated NVIDIA NeMo Sortformer runtime for local speaker diarization."""

import json
import os
import queue
import re
import shutil
import subprocess
import threading
from pathlib import Path


def runtime_dir(home):
    return Path(home) / "sortformer-runtime"


def python_path(home):
    return runtime_dir(home) / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def installed(home):
    return python_path(home).is_file() and (runtime_dir(home) / ".ready").is_file()


def _run(command, cancel_event=None):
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
        raise ValueError("Instale o uv para preparar o ambiente isolado do NVIDIA Sortformer.") from error


def install(home, report=None, cancel_event=None):
    uv = shutil.which("uv")
    if not uv:
        raise ValueError("Instale o uv para preparar o ambiente isolado do NVIDIA Sortformer.")
    root = runtime_dir(home)
    root.mkdir(parents=True, exist_ok=True)
    python = python_path(home)
    if not python.exists():
        if report:
            report("Criando ambiente Python isolado para NVIDIA NeMo…")
        _run([uv, "venv", "--python", "3.11", "--managed-python", str(root / ".venv")], cancel_event)
    if report:
        report("Instalando NVIDIA NeMo ASR/diarização (download grande, primeira vez)…")
    _run([uv, "pip", "install", "--python", str(python), "nemo_toolkit[asr]"], cancel_event)
    (root / ".ready").touch()
    return python


def analyze(home, audio, token="", report=None, *, cancel_event=None):
    from f5_tts.studio.chatterbox_backend import SynthesisCancelled

    python = python_path(home)
    if not installed(home):
        raise ValueError("Instale a diarização NVIDIA Sortformer nesta tela antes de usá-la.")
    request = {"audio": str(Path(audio).resolve()), "token": token.strip()}
    env = os.environ.copy()
    if token.strip():
        env["HF_TOKEN"] = token.strip()
    process = subprocess.Popen(
        [str(python), str(Path(__file__).with_name("sortformer_worker.py"))],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    events = queue.Queue()

    def read_output():
        for line in process.stdout:
            events.put(line)
        events.put(None)

    threading.Thread(target=read_output, daemon=True).start()
    process.stdin.write(json.dumps(request))
    process.stdin.close()
    result, tail = None, []
    while True:
        if cancel_event is not None and cancel_event.is_set():
            process.kill()
            process.wait()
            raise SynthesisCancelled
        try:
            line = events.get(timeout=0.25)
        except queue.Empty:
            if process.poll() is not None:
                break
            continue
        if line is None:
            break
        tail.append(line.strip())
        del tail[:-20]
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "progress" in item and report:
            report(item["progress"], item.get("message", "NVIDIA Sortformer"))
        if "turns" in item:
            result = item["turns"]
        if "error" in item:
            process.wait()
            message = item["error"]
            frames = re.findall(r'File "([^"\n]+)", line (\d+), in ([^\n]+)', item.get("traceback", ""))
            if frames:
                location = " → ".join(
                    f"{Path(filename).name}:{line} {function}" for filename, line, function in frames[-3:]
                )
                message = f"{message} · etapa interna: {location}"
            if "401" in message or "403" in message or "gated" in message.lower():
                message = "O download do modelo NVIDIA foi recusado pelo Hugging Face. Use um token de acesso de leitura; não é necessário solicitar acesso ao pyannote."
            raise ValueError(message[:600])
    code = process.wait()
    if code or result is None:
        message = tail[-1] if tail else "Falha ao executar o NVIDIA Sortformer."
        if "401" in message or "403" in message or "gated" in message.lower():
            message = "O download do modelo NVIDIA foi recusado pelo Hugging Face. Use um token de acesso de leitura; não é necessário solicitar acesso ao pyannote."
        raise ValueError(message[:600])
    return result
