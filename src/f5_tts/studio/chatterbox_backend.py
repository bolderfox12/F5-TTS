"""Run Chatterbox with the Python interpreter from its own virtual environment."""

import atexit
import gc
import json
import logging
import os
import queue
import select
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from textwrap import wrap

MODEL_ID = "chatterbox-multilingual-v3"
MODEL_NAME = "Chatterbox Multilingual V3"
DEFAULT_LANGUAGE = "pt"
LANGUAGES = {
    "pt": "Português",
    "en": "English",
    "es": "Español",
    "fr": "Français",
    "de": "Deutsch",
    "it": "Italiano",
    "ar": "العربية",
    "da": "Dansk",
    "el": "Ελληνικά",
    "fi": "Suomi",
    "he": "עברית",
    "hi": "हिन्दी",
    "ja": "日本語",
    "ko": "한국어",
    "ms": "Bahasa Melayu",
    "nl": "Nederlands",
    "no": "Norsk",
    "pl": "Polski",
    "ru": "Русский",
    "sv": "Svenska",
    "sw": "Kiswahili",
    "tr": "Türkçe",
    "zh": "中文",
}

IDLE_TIMEOUT_SECONDS = 300
FAST_MAX_CACHE_LEN = 1024
EOS_CHECK_STRIDE = 4
MAX_CONDITIONALS_CACHE = 16

_WORKER_LOCK = threading.Lock()
_WORKER_STATE = None


class SynthesisCancelled(Exception):
    """The caller cancelled a synthesis request."""


def chatterbox_python(workspace):
    environment = workspace / "chatterbox" / ".venv"
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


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
    """Stop any warm persistent Chatterbox worker and free GPU VRAM."""
    with _WORKER_LOCK:
        _stop_worker_unlocked()


atexit.register(release_worker)


def synthesize(python, text, reference, language, device, output, *, offline=False, cancel_event=None):
    synthesize_cast(
        python,
        [(reference, [(text, output)])],
        language,
        device,
        offline=offline,
        cancel_event=cancel_event,
    )


def synthesize_cast(python, cast, language, device, *, offline=False, cancel_event=None, on_progress=None):
    payload = {
        "cast": [
            {"reference": str(reference), "segments": [(text, str(path)) for text, path in segments]}
            for reference, segments in cast
        ],
        "language": language,
        "device": device,
        "offline": bool(offline),
    }
    paths = [Path(path) for actor in payload["cast"] for _, path in actor["segments"]]

    def report():
        on_progress(sum(path.is_file() for path in paths))

    _run_daemon(python, payload, offline=offline, cancel_event=cancel_event, on_poll=report if on_progress else None)


def identify_voices(python, samples, output, *, offline=False):
    _run_oneshot(python, {"samples": [str(path) for path in samples], "output": str(output)}, offline=offline)
    return json.loads(output.read_text(encoding="utf-8"))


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


def _run_daemon(python, payload, *, offline=False, cancel_event=None, on_poll=None):
    with _WORKER_LOCK:
        state = _get_or_start_worker(python, offline)
        process = state["process"]
        events = state["events"]
        stderr_lines = state["stderr"]
        stderr_lines.clear()
        line_payload = json.dumps(payload, ensure_ascii=False) + "\n"
        try:
            process.stdin.write(line_payload)
            process.stdin.flush()
        except OSError:
            _stop_worker_unlocked()
            state = _get_or_start_worker(python, offline)
            process = state["process"]
            events = state["events"]
            stderr_lines = state["stderr"]
            process.stdin.write(line_payload)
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
            if on_poll:
                on_poll()

        if worker_error or not completed:
            stderr = "\n".join(stderr_lines)
            logging.getLogger(__name__).error("Chatterbox failed: %s\n%s", worker_error or "worker exited", stderr)
            if process.poll() is not None or worker_error:
                _stop_worker_unlocked()
            raise RuntimeError("O Chatterbox falhou. Confira a instalação, o dispositivo e o log do Studio.")
    if on_poll:
        on_poll()


def _run_oneshot(python, payload, *, offline=False, cancel_event=None, on_poll=None):
    with subprocess.Popen(
        [str(python), "-I", str(Path(__file__).resolve())],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "HF_HUB_OFFLINE": "1"} if offline else None,
    ) as process:
        request = json.dumps(payload)
        while True:
            if cancel_event is not None and cancel_event.is_set():
                process.kill()
                process.communicate()
                raise SynthesisCancelled
            try:
                _, stderr = process.communicate(request, timeout=0.3 if cancel_event is not None or on_poll else None)
                break
            except subprocess.TimeoutExpired:
                request = None
                if on_poll:
                    on_poll()
        returncode = process.returncode
    if returncode:
        logging.getLogger(__name__).error("Chatterbox exited with status %s\n%s", returncode, stderr)
        raise RuntimeError("O Chatterbox falhou. Confira a instalação, o dispositivo e o log do Studio.")
    if on_poll:
        on_poll()


def _speaker_embeddings(request):
    import soundfile as sf
    import torch
    from chatterbox.models.voice_encoder import VoiceEncoder
    from chatterbox.mtl_tts import REPO_ID
    from huggingface_hub import hf_hub_download

    try:
        weights = hf_hub_download(REPO_ID, "ve.pt", local_files_only=True)
    except Exception:
        weights = hf_hub_download(REPO_ID, "ve.pt")
    encoder = VoiceEncoder()
    encoder.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    encoder.eval()
    embeddings = []
    for path in request["samples"]:
        samples, rate = sf.read(path, dtype="float32")
        embeddings.append(encoder.embeds_from_wavs([samples], sample_rate=rate).mean(axis=0).tolist())
    Path(request["output"]).write_text(json.dumps(embeddings), encoding="utf-8")


def _max_tokens_for_part(text):
    # S3 speech tokens run at 25 Hz. Allow generous headroom (~3.5 tokens/char + 120)
    # while preventing runaway 1000-token loops on short sentences.
    return min(750, max(200, int(len(text or "") * 3.5) + 120))


class _FastT3Decoder:
    """CUDA-Graphed BF16/FP16 StaticCache decoder for Chatterbox T3 (Llama 520M)."""

    def __init__(self, t3, *, dtype, max_cache_len=FAST_MAX_CACHE_LEN):
        import torch
        from transformers.cache_utils import StaticCache

        self.t3 = t3
        self.dtype = dtype
        self.device = t3.device
        self.max_cache_len = max_cache_len
        self.pos_table = t3.speech_pos_emb.emb.weight.to(dtype=dtype)
        self.kv_cache = StaticCache(config=t3.cfg, max_cache_len=max_cache_len)

        vocab_size = t3.hp.speech_tokens_dict_size
        ar = torch.arange(max_cache_len, device=self.device)
        neg_inf = torch.tensor(torch.finfo(dtype).min, dtype=dtype, device=self.device)
        self.causal_mask_table = torch.where(
            ar[None, :] <= ar[:, None],
            torch.zeros(1, dtype=dtype, device=self.device),
            neg_inf,
        )

        self.static_token = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.static_step = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.static_cache_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.static_pos_ids = torch.zeros((2, 1), dtype=torch.long, device=self.device)
        self.static_attn_mask = torch.zeros((2, 1, 1, max_cache_len), dtype=dtype, device=self.device)
        self.static_seen = torch.zeros((1, vocab_size), dtype=torch.bool, device=self.device)
        self.static_cfg = torch.tensor(0.5, dtype=torch.float32, device=self.device)
        self.static_rep = torch.tensor(1.2, dtype=torch.float32, device=self.device)
        self.static_inv_rep = torch.tensor(1.0 / 1.2, dtype=torch.float32, device=self.device)
        self.static_inv_temp = torch.tensor(1.0 / 0.8, dtype=torch.float32, device=self.device)
        self.static_min_p = torch.tensor(0.05, dtype=torch.float32, device=self.device)
        self.static_zero_mask = torch.zeros((2, 1, 1, 1), dtype=dtype, device=self.device)
        self.static_true = torch.ones((1, 1), dtype=torch.bool, device=self.device)
        self.token_buf = torch.empty((EOS_CHECK_STRIDE,), dtype=torch.long, device=self.device)
        self.graph = None
        self._capture_graph()

    def _decode_step(self):
        import torch

        idx4 = self.static_cache_pos.view(1, 1, 1, 1).expand(2, 1, 1, 1)
        self.static_attn_mask.scatter_(3, idx4, self.static_zero_mask)
        emb = self.t3.speech_emb(self.static_token) + self.pos_table.index_select(0, self.static_step).unsqueeze(0)
        emb2 = emb.expand(2, -1, -1)
        out = self.t3.tfmr(
            inputs_embeds=emb2,
            attention_mask=self.static_attn_mask,
            position_ids=self.static_pos_ids,
            past_key_values=self.kv_cache,
            cache_position=self.static_cache_pos,
            use_cache=True,
            return_dict=True,
        )
        logits_step = self.t3.speech_head(out.last_hidden_state[:, -1, :])
        cond = logits_step[0:1, :].float()
        uncond = logits_step[1:2, :].float()
        logits = cond + self.static_cfg * (cond - uncond)
        penalized = torch.where(logits < 0, logits * self.static_rep, logits * self.static_inv_rep)
        logits = torch.where(self.static_seen, penalized, logits)
        logits = logits * self.static_inv_temp
        probs = torch.softmax(logits, dim=-1)
        max_prob = probs.max(dim=-1, keepdim=True).values
        probs = torch.where(probs < max_prob * self.static_min_p, torch.zeros_like(probs), probs)
        next_tok = torch.multinomial(probs, num_samples=1)
        self.static_token.copy_(next_tok)
        self.static_seen.scatter_(1, next_tok, self.static_true)
        self.static_step.add_(1)
        self.static_cache_pos.add_(1)
        self.static_pos_ids.add_(1)
        return self.static_token

    def _capture_graph(self):
        import torch

        with torch.inference_mode():
            self.static_attn_mask.copy_(
                self.causal_mask_table[0].view(1, 1, 1, self.max_cache_len).expand(2, 1, 1, self.max_cache_len)
            )
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.static_cache_pos.fill_(10)
                    self.static_pos_ids.fill_(10)
                    self.static_step.fill_(1)
                    self._decode_step()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.static_cache_pos.fill_(10)
            self.static_pos_ids.fill_(10)
            self.static_step.fill_(1)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                self._decode_step()
            torch.cuda.synchronize()
            self.graph = graph

    def inference(
        self,
        *,
        t3_cond,
        text_tokens,
        max_new_tokens=750,
        temperature=0.8,
        cfg_weight=0.5,
        repetition_penalty=1.2,
        min_p=0.05,
        top_p=1.0,
    ):
        import torch

        t3 = self.t3
        if self.graph is None or top_p < 1.0:
            return t3.inference(
                t3_cond=t3_cond,
                text_tokens=text_tokens,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                cfg_weight=cfg_weight,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                top_p=top_p,
            )

        with torch.inference_mode():
            text_tokens = torch.atleast_2d(text_tokens).to(dtype=torch.long, device=self.device)
            init_speech = t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
            embeds, _ = t3.prepare_input_embeds(
                t3_cond=t3_cond,
                text_tokens=text_tokens,
                speech_tokens=init_speech,
                cfg_weight=cfg_weight,
            )
            bos_token = torch.tensor([[t3.hp.start_speech_token]], dtype=torch.long, device=self.device)
            bos_embed = t3.speech_emb(bos_token) + self.pos_table[0:1].unsqueeze(0)
            bos_embed = torch.cat([bos_embed, bos_embed], dim=0)
            inputs_embeds = torch.cat([embeds, bos_embed], dim=1).to(dtype=self.dtype)

            prefill_len = int(inputs_embeds.size(1))
            available = self.max_cache_len - prefill_len - 2
            if available < 64:
                return t3.inference(
                    t3_cond=t3_cond,
                    text_tokens=text_tokens,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    cfg_weight=cfg_weight,
                    repetition_penalty=repetition_penalty,
                    min_p=min_p,
                    top_p=top_p,
                )

            max_steps = min(int(max_new_tokens), available)
            prefill_pos = torch.arange(prefill_len, device=self.device, dtype=torch.long)
            prefill_mask = (
                self.causal_mask_table[:prefill_len, : self.max_cache_len]
                .view(1, 1, prefill_len, self.max_cache_len)
                .expand(2, 1, prefill_len, self.max_cache_len)
            )
            out = t3.tfmr(
                inputs_embeds=inputs_embeds,
                attention_mask=prefill_mask,
                position_ids=prefill_pos.unsqueeze(0).expand(2, -1),
                past_key_values=self.kv_cache,
                cache_position=prefill_pos,
                use_cache=True,
                return_dict=True,
            )
            logits_step = t3.speech_head(out.last_hidden_state[:, -1, :])

            rep = float(repetition_penalty)
            inv_rep = 1.0 / rep if rep != 0.0 else 1.0
            inv_temp = 1.0 / float(temperature) if temperature != 1.0 else 1.0
            self.static_cfg.fill_(float(cfg_weight))
            self.static_rep.fill_(rep)
            self.static_inv_rep.fill_(inv_rep)
            self.static_inv_temp.fill_(inv_temp)
            self.static_min_p.fill_(float(min_p))
            self.static_seen.zero_()
            self.static_seen[0, t3.hp.start_speech_token] = True

            # Sample first token from prefill logits
            cond = logits_step[0:1, :].float()
            uncond = logits_step[1:2, :].float()
            logits = cond + self.static_cfg * (cond - uncond)
            penalized = torch.where(logits < 0, logits * self.static_rep, logits * self.static_inv_rep)
            logits = torch.where(self.static_seen, penalized, logits)
            logits = logits * self.static_inv_temp
            probs = torch.softmax(logits, dim=-1)
            max_prob = probs.max(dim=-1, keepdim=True).values
            probs = torch.where(probs < max_prob * self.static_min_p, torch.zeros_like(probs), probs)
            first_tok = torch.multinomial(probs, num_samples=1)

            eos_id = int(t3.hp.stop_speech_token)
            first_id = int(first_tok.item())
            predicted = [first_id]
            if first_id == eos_id or max_steps <= 1:
                return torch.tensor([predicted], dtype=torch.long, device=self.device)

            self.static_token.copy_(first_tok)
            self.static_seen.scatter_(1, first_tok, self.static_true)
            self.static_step.fill_(1)
            self.static_cache_pos.fill_(prefill_len)
            self.static_pos_ids.fill_(prefill_len)
            self.static_attn_mask.copy_(
                self.causal_mask_table[prefill_len - 1]
                .view(1, 1, 1, self.max_cache_len)
                .expand(2, 1, 1, self.max_cache_len)
            )

            remaining = max_steps - 1
            while remaining > 0:
                chunk = min(EOS_CHECK_STRIDE, remaining)
                for k in range(chunk):
                    self.graph.replay()
                    self.token_buf[k].copy_(self.static_token[0, 0])
                ids = self.token_buf[:chunk].tolist()
                stopped = False
                for tok_id in ids:
                    predicted.append(tok_id)
                    if tok_id == eos_id:
                        stopped = True
                        break
                if stopped:
                    break
                remaining -= chunk

            return torch.tensor([predicted], dtype=torch.long, device=self.device)


def _load_model(device, *, offline=False):
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS, REPO_ID, _resolve_multilingual_t3_model
    from huggingface_hub import snapshot_download

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    t3_file = _resolve_multilingual_t3_model("v3")
    patterns = ["ve.pt", t3_file, "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"]
    try:
        ckpt_dir = Path(
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="model",
                revision="main",
                allow_patterns=patterns,
                token=os.getenv("HF_TOKEN"),
                local_files_only=True,
            )
        )
    except Exception:
        if offline:
            raise
        ckpt_dir = Path(
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="model",
                revision="main",
                allow_patterns=patterns,
                token=os.getenv("HF_TOKEN"),
            )
        )

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.set_float32_matmul_precision("high")

    model = ChatterboxMultilingualTTS.from_local(ckpt_dir, device, t3_model="v3")
    fast_t3 = None
    t3_dtype = None
    if use_cuda:
        t3_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model.t3.to(dtype=t3_dtype)
        if t3_dtype == torch.bfloat16:
            model.s3gen.flow.decoder.estimator.to(dtype=torch.bfloat16)
        try:
            fast_t3 = _FastT3Decoder(model.t3, dtype=t3_dtype, max_cache_len=FAST_MAX_CACHE_LEN)
        except Exception as error:
            logging.getLogger(__name__).warning("Chatterbox CUDA Graph unavailable (%s); using eager T3.", error)
            fast_t3 = None
    return model, fast_t3, t3_dtype


def _cast_t3_cond(t3_cond, dtype):
    if dtype is None:
        return t3_cond
    return type(t3_cond)(
        speaker_emb=t3_cond.speaker_emb.to(dtype=dtype),
        cond_prompt_speech_tokens=t3_cond.cond_prompt_speech_tokens,
        cond_prompt_speech_emb=(
            t3_cond.cond_prompt_speech_emb.to(dtype=dtype) if t3_cond.cond_prompt_speech_emb is not None else None
        ),
        emotion_adv=t3_cond.emotion_adv.to(dtype=dtype),
    )


def _get_conditionals(model, reference, conds_cache, t3_dtype):
    ref_path = Path(reference)
    try:
        stat = ref_path.stat()
        key = (str(ref_path.resolve()), stat.st_mtime_ns, stat.st_size)
    except OSError:
        key = (str(reference), 0, 0)

    cached = conds_cache.get(key)
    if cached is not None:
        conds_cache.move_to_end(key)
        model.conds = cached
        return cached

    model.prepare_conditionals(str(reference))
    if t3_dtype is not None:
        model.conds.t3 = _cast_t3_cond(model.conds.t3, t3_dtype)
    conds_cache[key] = model.conds
    while len(conds_cache) > MAX_CONDITIONALS_CACHE:
        conds_cache.popitem(last=False)
    return model.conds


def _generate_part(model, fast_t3, text, language_id):
    import torch
    import torch.nn.functional as F
    from chatterbox.models.s3tokenizer import S3_TOKEN_RATE, drop_invalid_tokens
    from chatterbox.mtl_tts import S3GEN_SR, SUPPORTED_LANGUAGES, punc_norm

    if fast_t3 is None:
        return model.generate(text, language_id=language_id).detach().cpu().reshape(-1).numpy()

    if language_id and language_id.lower() not in SUPPORTED_LANGUAGES:
        supported_langs = ", ".join(SUPPORTED_LANGUAGES.keys())
        raise ValueError(f"Unsupported language_id '{language_id}'. Supported languages: {supported_langs}")

    normalized = punc_norm(text)
    text_tokens = model.tokenizer.text_to_tokens(
        normalized, language_id=language_id.lower() if language_id else None
    ).to(model.device)
    text_tokens = torch.cat([text_tokens, text_tokens], dim=0)
    text_tokens = F.pad(text_tokens, (1, 0), value=model.t3.hp.start_text_token)
    text_tokens = F.pad(text_tokens, (0, 1), value=model.t3.hp.stop_text_token)

    with torch.inference_mode():
        speech_tokens = fast_t3.inference(
            t3_cond=model.conds.t3,
            text_tokens=text_tokens,
            max_new_tokens=_max_tokens_for_part(normalized),
            temperature=0.8,
            cfg_weight=0.5,
            repetition_penalty=1.2,
            min_p=0.05,
            top_p=1.0,
        )
        speech_tokens = drop_invalid_tokens(speech_tokens[0]).to(model.device)
        wav, _ = model.s3gen.inference(speech_tokens=speech_tokens, ref_dict=model.conds.gen)
        wav = wav.squeeze(0).detach().cpu().numpy()
        n_tokens = int(speech_tokens.shape[-1])
        st_len = max(1, n_tokens - 1)
        wav = wav[: st_len * (S3GEN_SR // S3_TOKEN_RATE)]
        return model.watermarker.apply_watermark(wav, sample_rate=model.sr)


def _process_request(request, loaded, *, emit_events=False):
    if "samples" in request:
        _speaker_embeddings(request)
        return

    import soundfile as sf
    import torch

    device = request["device"]
    offline = bool(request.get("offline"))
    model_key = (device, offline)
    if loaded.get("key") != model_key:
        if loaded.get("model") is not None:
            loaded["fast_t3"] = None
            loaded["model"] = None
            loaded["conds_cache"].clear()
            loaded["key"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        model, fast_t3, t3_dtype = _load_model(device, offline=offline)
        loaded["key"] = model_key
        loaded["model"] = model
        loaded["fast_t3"] = fast_t3
        loaded["t3_dtype"] = t3_dtype
    else:
        model = loaded["model"]
        fast_t3 = loaded["fast_t3"]
        t3_dtype = loaded["t3_dtype"]

    conds_cache = loaded["conds_cache"]
    for actor in request["cast"]:
        _get_conditionals(model, actor["reference"], conds_cache, t3_dtype)
        for text, path in actor["segments"]:
            target = Path(path)
            draft = target.with_name(target.name + ".part")
            with sf.SoundFile(
                draft, mode="w", format="WAV", samplerate=model.sr, channels=1, subtype="FLOAT"
            ) as output:
                # Keep each request short enough for the model's speech token limit.
                for part in wrap(" ".join(text.split()), width=180, break_on_hyphens=False):
                    samples = _generate_part(model, fast_t3, part, request["language"])
                    output.write(samples)
            draft.replace(target)
            if emit_events:
                print(json.dumps({"segment_done": True}), flush=True)


def _readline_with_timeout(timeout):
    if os.name == "nt":
        return sys.stdin.readline()
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        return None
    return sys.stdin.readline()


def main():
    daemon = "--daemon" in sys.argv[1:]
    loaded = {"key": None, "model": None, "fast_t3": None, "t3_dtype": None, "conds_cache": OrderedDict()}
    if not daemon:
        request = json.load(sys.stdin)
        _process_request(request, loaded, emit_events=False)
        return

    while True:
        line = _readline_with_timeout(IDLE_TIMEOUT_SECONDS)
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            _process_request(request, loaded, emit_events=True)
            print(json.dumps({"done": True}), flush=True)
        except Exception as error:
            logging.getLogger(__name__).exception("Chatterbox daemon request failed")
            print(json.dumps({"error": str(error)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
