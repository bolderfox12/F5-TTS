"""Local narration projects, subtitles, translation and audio processing."""

import gc
import hashlib
import json
import logging
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import soundfile as sf
import torch
import torchaudio

from f5_tts.audio import local_audio_input
from f5_tts.studio import chatterbox_backend as chatterbox, qwen3_tts_backend as qwen3_tts
from f5_tts.studio.dubbing_transcript import normalized_words, repeated_text, same_timed_line
from f5_tts.studio.transcription_gaps import merge_recovered, recovery_windows, speech_band, speech_segments


LANGUAGES = {
    "pt": "por_Latn",
    "en": "eng_Latn",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "ko": "kor_Hang",
    "ja": "jpn_Jpan",
    "zh": "zho_Hans",
}
KOTOBA_WHISPER_JA = "kotoba-tech/kotoba-whisper-v2.0"
ASR_MODELS = {"openai/whisper-small", "openai/whisper-large-v3-turbo", KOTOBA_WHISPER_JA}
FASTER_WHISPER_MODELS = {
    "openai/whisper-small": "small",
    "openai/whisper-large-v3-turbo": "large-v3-turbo",
}
ABBREVIATION_END = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|st|sr|sra|prof|jr|vs)\.|(?:\b[a-z]\.){2,4}|\.{2,})$",
    re.IGNORECASE,
)
SRT_TIMING = re.compile(
    r"(\d{1,3}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*"
    r"(\d{1,3}):(\d{2}):(\d{2})[,.](\d{3})"
)


def _ends_sentence(text):
    stripped = (text or "").strip()
    if not stripped:
        return False
    if stripped.endswith(("!", "?", "。", "！", "？")):
        return True
    if stripped.endswith("."):
        return ABBREVIATION_END.search(stripped) is None
    return False


def _clamp_word_span(audio, start, end, text):
    """Tighten impossibly long single-word Whisper spans to their active vocal burst."""
    span = end - start
    max_word = max(1.8, len(text) * 0.22)
    if span <= max_word:
        return start, end
    first = max(0, min(len(audio), round(start * 16000)))
    last = max(first, min(len(audio), round(end * 16000)))
    segment = audio[first:last]
    step = 640  # 40 ms at 16 kHz
    frame_count = len(segment) // step
    if frame_count < 2:
        return start, min(end, start + max_word)
    vocal = speech_band(segment, 16000)
    rms = np.sqrt(np.mean(np.square(vocal[: frame_count * step].reshape(-1, step)), axis=1))
    peak = float(rms.max(initial=0.0))
    if peak < 0.0012:
        return start, min(end, start + max_word)
    active = np.flatnonzero(rms >= max(0.0015, peak * 0.18))
    if active.size == 0:
        return start, min(end, start + max_word)
    groups = np.split(active, np.flatnonzero(np.diff(active) > 9) + 1)
    best = max(groups, key=lambda group: float(rms[group].sum()))
    new_start = max(start, start + best[0] * step / 16000 - 0.08)
    new_end = min(end, start + (best[-1] + 1) * step / 16000 + 0.08)
    if new_end - new_start > max_word * 1.6:
        peak_index = int(best[int(np.argmax(rms[best]))])
        center = start + (peak_index + 0.5) * step / 16000
        new_start = max(start, center - max_word * 0.5)
        new_end = min(end, center + max_word * 0.5)
    if new_end <= new_start:
        return start, min(end, start + max_word)
    return float(new_start), float(new_end)


def _speaker_for_span(start, end, speaker_turns):
    """Map a word or segment span to its speaker turn, falling back to the nearest turn."""
    coverage = {}
    for turn in speaker_turns:
        shared = min(end, turn["end"]) - max(start, turn["start"])
        if shared > 0:
            speaker = turn["speaker"]
            coverage[speaker] = coverage.get(speaker, 0.0) + shared
    if coverage:
        return max(coverage, key=coverage.get), coverage
    nearest = min(
        speaker_turns,
        key=lambda turn: max(0.0, start - turn["end"], turn["start"] - end),
    )
    return nearest["speaker"], {nearest["speaker"]: max(0.01, end - start)}


def _build_faster_whisper_asr(model_id, cuda, offline):
    """Optional faster-whisper backend with native Silero VAD and word timestamps."""
    repo = FASTER_WHISPER_MODELS.get(model_id)
    if not repo:
        return None
    try:
        from faster_whisper import WhisperModel
    except Exception:
        logging.getLogger(__name__).info(
            "faster-whisper is not installed; using the Transformers ASR backend instead."
        )
        return None
    try:
        model = WhisperModel(
            repo,
            device="cuda" if cuda else "cpu",
            compute_type="float16" if cuda else "int8",
            local_files_only=offline,
        )
    except Exception:
        logging.getLogger(__name__).warning("faster-whisper unavailable for %s; falling back to transformers.", model_id)
        return None

    class _FasterWhisperAdapter:
        is_faster_whisper = True

        def detect_language_code(self, samples):
            sample = np.asarray(samples[: min(len(samples), 30 * 16000)], dtype=np.float32)
            _, info = model.transcribe(sample, vad_filter=True, without_timestamps=True)
            return getattr(info, "language", None)

        def __call__(self, audio_input, **call_options):
            raw = np.asarray(audio_input["raw"], dtype=np.float32)
            gen = call_options.get("generate_kwargs") or {}
            want_words = call_options.get("return_timestamps") == "word"
            kwargs = {
                "task": gen.get("task", "transcribe"),
                "language": gen.get("language") or None,
                "word_timestamps": want_words,
                "vad_filter": True,
                "condition_on_previous_text": gen.get("condition_on_prev_tokens", True),
            }
            if "no_speech_threshold" in gen:
                kwargs["no_speech_threshold"] = gen["no_speech_threshold"]
            if "logprob_threshold" in gen:
                kwargs["log_prob_threshold"] = gen["logprob_threshold"]
            if "temperature" in gen:
                kwargs["temperature"] = gen["temperature"]
            segments_iter, _ = model.transcribe(raw, **kwargs)
            chunks = []
            texts = []
            for seg in segments_iter:
                texts.append(seg.text)
                if want_words and getattr(seg, "words", None):
                    for word in seg.words:
                        chunks.append({"text": word.word, "timestamp": (float(word.start), float(word.end))})
                else:
                    chunks.append({"text": seg.text, "timestamp": (float(seg.start), float(seg.end))})
            return {"text": "".join(texts).strip(), "chunks": chunks}

    return _FasterWhisperAdapter()


def srt_time(seconds):
    milliseconds = max(0, round(float(seconds) * 1000))
    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"


def subtitles(segments):
    return (
        "\n\n".join(
            f"{i}\n{srt_time(s['start'])} --> {srt_time(s['end'])}\n{s['text'].strip()}"
            for i, s in enumerate(segments, 1)
        )
        + "\n"
    )


class LocalTools:
    def narrations(self):
        return self.read().get("narrations", [])

    def narration(self, identifier):
        item = next((p for p in self.narrations() if p["id"] == identifier), None)
        if item is None:
            raise ValueError("Abra um projeto de narração existente.")
        return item

    def create_narration(self, name, script, voice):
        if not name or not name.strip() or not script or not script.strip():
            raise ValueError("Dê um nome ao projeto e escreva o roteiro.")
        if voice not in {v["id"] for v in self.read()["voices"]}:
            raise ValueError("Salve uma referência em Minhas vozes e escolha a voz inicial.")
        paragraphs = []
        for paragraph in re.split(r"\n\s*\n", script.strip()):
            words, chunk = paragraph.split(), ""
            for word in words:
                if len(chunk) + len(word) > 1200 and chunk:
                    paragraphs.append(chunk)
                    chunk = ""
                chunk += (" " if chunk else "") + word
            if chunk:
                paragraphs.append(chunk)
        project = {
            "id": uuid4().hex,
            "name": name.strip(),
            "blocks": [
                {"id": uuid4().hex, "text": text, "voice": voice, "pause": 0.4, "render": None} for text in paragraphs
            ],
            "mix": None,
        }
        with self._storage:
            data = self.read()
            data.setdefault("narrations", []).append(project)
            self.write(data)
        return project

    def edit_block(self, project_id, block_id, text, voice, pause):
        if not text or not text.strip() or not 0 <= float(pause) <= 10:
            raise ValueError("Escreva o trecho e escolha uma pausa entre 0 e 10 segundos.")
        with self._storage:
            data = self.read()
            if voice not in {v["id"] for v in data["voices"]}:
                raise ValueError("Escolha uma voz salva.")
            project = next((p for p in data.get("narrations", []) if p["id"] == project_id), None)
            block = next((b for b in project["blocks"] if b["id"] == block_id), None) if project else None
            if block is None:
                raise ValueError("Selecione um trecho do projeto.")
            block.update(text=text.strip(), voice=voice, pause=float(pause))
            project["mix"] = None
            self.write(data)
        return self.narration(project_id)

    def move_block(self, project_id, block_id, direction):
        if direction not in (-1, 1):
            raise ValueError("Direção inválida.")
        with self._storage:
            data = self.read()
            project = next((p for p in data.get("narrations", []) if p["id"] == project_id), None)
            if not project:
                raise ValueError("Projeto não encontrado.")
            ids = [b["id"] for b in project["blocks"]]
            if block_id not in ids:
                raise ValueError("Selecione um trecho.")
            index = ids.index(block_id)
            target = index + direction
            if 0 <= target < len(ids):
                project["blocks"][index], project["blocks"][target] = (
                    project["blocks"][target],
                    project["blocks"][index],
                )
                project["mix"] = None
                self.write(data)
        return self.narration(project_id)

    def set_narration_model(self, project_id, model_project=None, checkpoint=None):
        if model_project and checkpoint not in self.checkpoints(model_project):
            raise ValueError("Escolha um checkpoint do projeto treinado.")
        with self._storage:
            data = self.read()
            project = next((p for p in data.get("narrations", []) if p["id"] == project_id), None)
            if not project:
                raise ValueError("Abra um projeto de narração.")
            for block in project["blocks"]:
                block.update(model_project=model_project or None, checkpoint=checkpoint if model_project else None)
            project["mix"] = None
            self.write(data)
        return self.narration(project_id)

    def set_pronunciations(self, source):
        rules = {}
        for line in source.splitlines():
            if not line.strip():
                continue
            if "=" not in line:
                raise ValueError("Use uma regra por linha: palavra = como ler.")
            word, reading = (part.strip() for part in line.split("=", 1))
            if not word or not reading or len(word) > 100 or len(reading) > 500:
                raise ValueError("Informe uma palavra e uma leitura válidas.")
            if word.casefold() in {key.casefold() for key in rules}:
                raise ValueError("Não repita a mesma palavra no dicionário.")
            rules[word] = reading
        if len(rules) > 100:
            raise ValueError("Use no máximo 100 regras de pronúncia.")
        with self._storage:
            data = self.read()
            data["pronunciations"] = rules
            self.write(data)

    @staticmethod
    def pronounce(text, rules):
        if not rules:
            return text
        normalized = {key.casefold(): value for key, value in rules.items()}
        pattern = (
            r"(?<!\w)(?:" + "|".join(re.escape(word) for word in sorted(rules, key=len, reverse=True)) + r")(?!\w)"
        )
        return re.sub(pattern, lambda match: normalized[match.group(0).casefold()], text, flags=re.IGNORECASE)

    @staticmethod
    def model_version(checkpoint):
        if checkpoint and Path(checkpoint).is_file():
            stat = Path(checkpoint).stat()
            return [stat.st_mtime_ns, stat.st_size]
        return None

    def block_signature(self, block, settings=None, spoken_text=None, model_version=None):
        data = self.read()
        voice = next((v for v in data["voices"] if v["id"] == block["voice"]), None)
        settings = settings or data["settings"]
        payload = {
            "text": block["text"],
            "voice": voice,
            "spoken_text": spoken_text
            if spoken_text is not None
            else self.pronounce(block["text"], data.get("pronunciations", {})),
            "model_project": block.get("model_project"),
            "checkpoint": block.get("checkpoint"),
            "model_version": model_version
            if model_version is not None
            else self.model_version(block.get("checkpoint")),
            "steps": settings["steps"],
            "speed": settings["speed"],
        }
        if block.get("model_project"):
            vocabulary = self.project_vocabulary(block["model_project"])
            payload["vocabulary_version"] = self.model_version(vocabulary)
        external_clone_model = block.get("model_id") in (chatterbox.MODEL_ID, *qwen3_tts.MODEL_IDS)
        if "precision" in settings and not external_clone_model:
            payload["precision"] = settings["precision"]
        if external_clone_model:
            payload.update(model_id=block.get("model_id"), language=block.get("language", chatterbox.DEFAULT_LANGUAGE))
            payload.pop("steps")
            payload.pop("speed")
        elif block.get("model_id", "original") != "original":
            model = next((m for m in data.get("models", []) if m["id"] == block["model_id"]), None)
            payload["registered_model"] = model
            payload["model_version"] = (
                model_version
                if model_version is not None
                else self.model_version(model["checkpoint"] if model else None)
            )
            payload["vocabulary_version"] = self.model_version(model["vocabulary"] if model else None)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def render_block(self, project_id, block_id):
        project = self.narration(project_id)
        block = next((b for b in project["blocks"] if b["id"] == block_id), None)
        if block is None:
            raise ValueError("Selecione um trecho para gerar.")
        entry = self.generate(
            block["text"],
            voice_id=block["voice"],
            project=block.get("model_project"),
            checkpoint=block.get("checkpoint"),
            model_id=block.get("model_id", "original"),
            language=block.get("language", chatterbox.DEFAULT_LANGUAGE),
        )
        signature = self.block_signature(
            block,
            {"steps": entry["steps"], "speed": entry["speed"]},
            entry.get("spoken_text", entry["text"]),
            entry.get("model_version"),
        )
        with self._storage:
            data = self.read()
            current = next(p for p in data["narrations"] if p["id"] == project_id)
            current_block = next(b for b in current["blocks"] if b["id"] == block_id)
            current_block["render"] = {"entry": entry["id"], "path": entry["path"], "signature": signature}
            current["mix"] = None
            self.write(data)
        return entry

    def block_ready(self, block):
        return bool(
            block["render"]
            and block["render"]["signature"] == self.block_signature(block)
            and Path(block["render"]["path"]).is_file()
        )

    def stop_render(self):
        self._render_cancel.set()
        return "Parada solicitada. O trecho atual termina antes de parar."

    def render_narration(self, project_id):
        self._render_cancel.clear()
        try:
            blocks = self.narration(project_id)["blocks"]
            for index, block in enumerate(blocks):
                if self._render_cancel.is_set():
                    raise ValueError("Geração interrompida. Os trechos já prontos foram preservados.")
                self.render_status = f"Trecho {index + 1} de {len(blocks)}"
                if not self.block_ready(block):
                    self.render_block(project_id, block["id"])
            if self._render_cancel.is_set():
                raise ValueError("Geração interrompida. Os trechos já prontos foram preservados.")
            self.render_status = "Trechos gerados. Exportando…"
            result = self.export_narration(project_id)
            self.render_status = "Narração pronta."
            return result
        except Exception as error:
            self.render_status = str(error)
            raise

    def export_narration(self, project_id):
        project = self.narration(project_id)
        segments, audio_parts, cursor = [], [], 0
        for index, block in enumerate(project["blocks"]):
            if not self.block_ready(block):
                raise ValueError("Gere novamente os trechos novos ou alterados antes de exportar.")
            audio, rate = sf.read(block["render"]["path"], dtype="float32", always_2d=True)
            mono = torch.from_numpy(audio.mean(axis=1).copy())
            if rate != 24000:
                mono = torchaudio.functional.resample(mono, rate, 24000)
            audio_parts.append(mono.numpy())
            character = next(
                (c["name"] for c in project.get("characters", []) if c["id"] == block.get("character")), None
            )
            caption = f"{character}: {block['text']}" if character else block["text"]
            segments.append({"start": cursor / 24000, "end": (cursor + len(mono)) / 24000, "text": caption})
            cursor += len(mono)
            if index < len(project["blocks"]) - 1:
                pause = np.zeros(round(block["pause"] * 24000), dtype=np.float32)
                audio_parts.append(pause)
                cursor += len(pause)
        if not audio_parts:
            raise ValueError("O projeto não tem trechos.")
        identifier = uuid4().hex
        wav = self.outputs / (identifier + ".wav")
        srt = self.outputs / (identifier + ".srt")
        sf.write(wav, np.concatenate(audio_parts), 24000)
        srt.write_text(subtitles(segments), encoding="utf-8")
        result = {"path": str(wav), "srt": str(srt), "segments": segments}
        with self._storage:
            data = self.read()
            current = next(p for p in data["narrations"] if p["id"] == project_id)
            if (
                current["blocks"] != project["blocks"]
                or current.get("characters") != project.get("characters")
                or not all(self.block_ready(block) for block in current["blocks"])
            ):
                raise ValueError("O roteiro foi alterado durante a exportação. Exporte novamente.")
            current["mix"] = result
            self.write(data)
        return result

    def transcripts(self):
        return self.read().get("transcripts", [])

    def transcript(self, identifier):
        item = next((t for t in self.transcripts() if t["id"] == identifier), None)
        if item is None:
            raise ValueError("Abra uma transcrição existente.")
        return item

    def store_transcript(self, record):
        record = {**record}
        record.setdefault("id", uuid4().hex)
        record["text"] = " ".join(s["text"].strip() for s in record["segments"])
        txt = self.outputs / (record["id"] + ".txt")
        srt = self.outputs / (record["id"] + ".srt")
        txt.write_text(record["text"], encoding="utf-8")
        srt.write_text(subtitles(record["segments"]), encoding="utf-8")
        record.update(txt=str(txt), srt=str(srt))
        with self._storage:
            data = self.read()
            records = data.setdefault("transcripts", [])
            existing = next((t for t in records if t["id"] == record["id"]), None)
            if existing is None:
                records.insert(0, record)
            else:
                existing.clear()
                existing.update(record)
            self.write(data)
        return record

    def edit_transcript(self, identifier, segment_index, text):
        if not text or not text.strip():
            raise ValueError("O texto do trecho não pode ficar vazio.")
        with self._storage:
            record = self.transcript(identifier)
            if not 0 <= int(segment_index) < len(record["segments"]):
                raise ValueError("Trecho inválido.")
            record["segments"][int(segment_index)]["text"] = text.strip()
            return self.store_transcript(record)

    def _release_speech_model(self, *, keep_qwen=False, keep_chatterbox=False):
        if not keep_qwen:
            qwen3_tts.release_worker()
        if not keep_chatterbox:
            chatterbox.release_worker()
        self._model, self._model_key = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def transcribe_audio(self, source, language="pt", model_id="openai/whisper-small"):
        return self._transcribe_audio(str(self.managed_upload(source)), language, model_id, save_record=True)

    def transcribe_reference(self, source):
        source = self.validate_reference(str(self._managed_asset(source)), allow_external=True)
        return self._transcribe_audio(source, "", "openai/whisper-small", save_record=False)

    def _transcribe_audio(
        self,
        source,
        language,
        model_id,
        *,
        save_record,
        return_segments=False,
        recover_missing=False,
        on_recovery=None,
        short_lines=False,
        on_review=None,
        cancel_event=None,
        return_language=False,
        resume_state=None,
        on_checkpoint=None,
        speech_windows=None,
        speaker_turns=None,
    ):
        from f5_tts.studio.chatterbox_backend import SynthesisCancelled

        def check_cancelled():
            if cancel_event is not None and cancel_event.is_set():
                raise SynthesisCancelled

        if model_id not in ASR_MODELS:
            raise ValueError("Escolha um modelo de transcrição da lista.")
        auto_language = language == "auto" or (language == "" and return_language)
        if resume_state and resume_state.get("language") in LANGUAGES:
            language = resume_state["language"]
            auto_language = False
        if model_id == KOTOBA_WHISPER_JA and language not in {"", "auto", "ja"}:
            raise ValueError("Kotoba-Whisper é especializado em japonês. Selecione japonês como idioma de origem.")
        if language and language != "auto" and language not in LANGUAGES:
            raise ValueError("Idioma não suportado pelo seletor.")
        if not self._operation.acquire(blocking=False):
            raise ValueError("Aguarde a operação em execução.")
        try:
            check_cancelled()
            self._release_speech_model()
            asr = getattr(self, "_asr_factory", None)
            if asr is None:
                offline = bool(self.read().get("offline", False))
                device = self.read()["settings"]["device"]
                cuda = torch.cuda.is_available() and device != "cpu"
                asr = _build_faster_whisper_asr(model_id, cuda, offline)
                if asr is None:
                    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

                    if model_id == KOTOBA_WHISPER_JA:
                        model_options = {"local_files_only": offline}
                        if cuda:
                            model_options.update(torch_dtype=torch.float16, attn_implementation="sdpa")
                        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, **model_options)
                    else:
                        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, local_files_only=offline)
                    processor = AutoProcessor.from_pretrained(model_id, local_files_only=offline)
                    asr = pipeline(
                        "automatic-speech-recognition",
                        model=model,
                        tokenizer=processor.tokenizer,
                        feature_extractor=processor.feature_extractor,
                        device=0 if cuda else -1,
                    )
            import librosa

            local_audio_input(source)
            samples, _ = librosa.load(source, sr=16000, mono=True)
            duration = len(samples) / 16000
            if duration < 0.1:
                raise ValueError("O arquivo não contém áudio suficiente.")
            use_faster_whisper = getattr(asr, "is_faster_whisper", False) is True
            if auto_language:
                if model_id == KOTOBA_WHISPER_JA:
                    language = "ja"
                elif use_faster_whisper:
                    detected_code = asr.detect_language_code(samples)
                    if detected_code not in LANGUAGES:
                        raise ValueError(
                            "O idioma detectado não está disponível neste Studio. Escolha o idioma original manualmente."
                        )
                    language = detected_code
                else:
                    model = getattr(asr, "model", None)
                    feature_extractor = getattr(asr, "feature_extractor", None)
                    tokenizer = getattr(asr, "tokenizer", None)
                    if model is None or feature_extractor is None or tokenizer is None:
                        raise ValueError("Não foi possível detectar o idioma automaticamente neste modelo ASR.")
                    sample = samples[: min(len(samples), 30 * 16000)]
                    features = feature_extractor(sample, sampling_rate=16000, return_tensors="pt").input_features
                    features = features.to(device=model.device, dtype=model.dtype)
                    with torch.inference_mode():
                        language_ids = model.detect_language(input_features=features)
                    token = tokenizer.convert_ids_to_tokens(int(language_ids[0]))
                    detected = re.fullmatch(r"<\|([a-z]{2,3})\|>", token)
                    if detected is None or detected.group(1) not in LANGUAGES:
                        raise ValueError(
                            "O idioma detectado não está disponível neste Studio. Escolha o idioma original manualmente."
                        )
                    language = detected.group(1)

            active_turns = list(speaker_turns) if speaker_turns else None

            def recognize(audio, offset=0, *, retry=False):
                check_cancelled()
                length = len(audio) / 16000
                if length < 0.1:
                    return []
                language_option = "ja" if model_id == KOTOBA_WHISPER_JA else language
                options = {"task": "transcribe", **({"language": language_option} if language_option else {})}
                if short_lines:
                    options["condition_on_prev_tokens"] = False
                if retry:
                    # Whisper's silence check also needs the average token log probability.
                    options.update(
                        condition_on_prev_tokens=False,
                        no_speech_threshold=0.8,
                        logprob_threshold=-1.0,
                        temperature=(0.0,),
                    )

                def audio_input():
                    # Transformers removes keys from this mapping while preprocessing.
                    # Build a fresh one for every fallback/retry invocation.
                    return {"raw": audio, "sampling_rate": 16000}

                call_options = {
                    "return_timestamps": ("word" if short_lines else True)
                    if model_id != KOTOBA_WHISPER_JA
                    else True,
                    "generate_kwargs": options,
                }
                # Only enable experimental seq2seq chunking if a single slice exceeds Whisper's 30 s window.
                if model_id != KOTOBA_WHISPER_JA and not use_faster_whisper and length > 29.5:
                    call_options.update(chunk_length_s=30, batch_size=1)
                try:
                    result = asr(audio_input(), **call_options)
                except (RuntimeError, ValueError) as error:
                    message = str(error).lower()
                    if "torch.cat()" not in message or "non-empty list of tensors" not in message:
                        raise
                    logging.getLogger(__name__).warning(
                        "Whisper returned an empty timestamp chunk; retrying with segment timestamps."
                    )
                    try:
                        call_options["return_timestamps"] = True
                        result = asr(audio_input(), **call_options)
                    except (RuntimeError, ValueError) as fallback_error:
                        fallback_message = str(fallback_error).lower()
                        if (
                            "torch.cat()" not in fallback_message
                            or "non-empty list of tensors" not in fallback_message
                        ):
                            raise
                        midpoint = len(audio) // 2
                        if length <= 0.75 or midpoint <= 0 or midpoint >= len(audio):
                            logging.getLogger(__name__).warning(
                                "Whisper could not timestamp a short audio fragment; skipping it to preserve sync."
                            )
                            return []
                        logging.getLogger(__name__).warning(
                            "Whisper could not timestamp an audio chunk; splitting it and retrying with timestamps."
                        )
                        first_half = recognize(audio[:midpoint], offset, retry=True)
                        second_half = recognize(audio[midpoint:], offset + midpoint / 16000, retry=True)
                        return first_half + second_half
                check_cancelled()
                chunks = result.get("chunks") or [{"text": result.get("text", ""), "timestamp": (0, length)}]
                word_mode = short_lines and call_options["return_timestamps"] == "word"
                rows = []
                words = 0
                previous_word = None
                max_words = 18 if active_turns else 14
                max_line_seconds = 7.0 if active_turns else 5.0
                max_pause_seconds = 0.55 if active_turns else 0.35
                for chunk in chunks:
                    raw_text = chunk["text"]
                    text = raw_text.strip()
                    if not text:
                        continue
                    local_start, local_end = chunk.get("timestamp", (0, length))
                    if short_lines and local_start is not None and local_end is not None:
                        word = {"start": local_start, "end": local_end, "text": text}
                        if previous_word and same_timed_line(previous_word, word):
                            continue
                        previous_word = word
                    local_start = float(local_start or 0)
                    local_end = min(length, float(local_end if local_end is not None else length))
                    if word_mode and local_end > local_start:
                        local_start, local_end = _clamp_word_span(audio, local_start, local_end, text)
                    start = max(rows[-1]["end"] if rows else offset, offset + local_start)
                    end = offset + local_end
                    if end > start:
                        word_speaker = None
                        word_cov = None
                        if active_turns:
                            word_speaker, word_cov = _speaker_for_span(start, end, active_turns)
                        if short_lines and rows:
                            line = rows[-1]
                            same_speaker = (not active_turns) or (line.get("speaker") == word_speaker)
                            if (
                                same_speaker
                                and words < max_words
                                and end - line["start"] <= max_line_seconds
                                and start - line["end"] < max_pause_seconds
                                and not _ends_sentence(line["text"])
                            ):
                                separator = " " if raw_text[:1].isspace() else ""
                                line["text"] += separator + text
                                line["end"] = end
                                if active_turns and word_cov:
                                    cov = line["_speaker_cov"]
                                    for spk, shared in word_cov.items():
                                        cov[spk] = cov.get(spk, 0.0) + shared
                                words += 1
                                continue
                        entry = {"start": start, "end": end, "text": text}
                        if active_turns and word_speaker is not None:
                            entry["speaker"] = word_speaker
                            entry["_speaker_cov"] = dict(word_cov or {})
                        rows.append(entry)
                        words = 1
                if active_turns:
                    for row in rows:
                        cov = row.pop("_speaker_cov", None) or {}
                        primary = row.get("speaker")
                        line_len = max(0.05, row["end"] - row["start"])
                        row["overlap"] = any(
                            spk != primary and shared > 0.12 and shared / line_len >= 0.12
                            for spk, shared in cov.items()
                        )
                return rows

            cached_segments = resume_state.get("segments") if isinstance(resume_state, dict) else None
            if cached_segments:
                segments = cached_segments
                transcription_complete = bool(resume_state.get("complete"))
            else:
                windows_to_run = list(speech_windows) if speech_windows else None
                if windows_to_run is None and not use_faster_whisper and duration > 29.5:
                    detected_windows = speech_segments(samples, 16000, max_window=24.0)
                    if detected_windows:
                        windows_to_run = detected_windows
                if windows_to_run:
                    segments = []
                    for win_start, win_end in windows_to_run:
                        first = max(0, min(len(samples), round(win_start * 16000)))
                        last = max(first, min(len(samples), round(win_end * 16000)))
                        if last - first >= 1600:
                            segments.extend(recognize(samples[first:last], first / 16000))
                    segments.sort(key=lambda row: (row["start"], row["end"]))
                else:
                    segments = recognize(samples)
                if short_lines and any(
                    len(normalized_words(row["text"])) >= 7 and repeated_text(row["text"]) for row in segments
                ):
                    if on_review:
                        on_review()
                    reviewed = []
                    for row in segments:
                        original_words = normalized_words(row["text"])
                        if len(original_words) < 7 or not repeated_text(row["text"]):
                            reviewed.append(row)
                            continue
                        first, last = round(row["start"] * 16000), round(row["end"] * 16000)
                        retry_lines = recognize(samples[first:last], first / 16000, retry=True)
                        retry_text = " ".join(line["text"] for line in retry_lines)
                        overlap = set(original_words) & set(normalized_words(retry_text))
                        reviewed.extend(retry_lines if overlap and not repeated_text(retry_text) else [row])
                    segments = reviewed
                transcription_complete = False
                if on_checkpoint:
                    on_checkpoint(segments, language, False)
            if recover_missing and not transcription_complete:
                windows = recovery_windows(samples, 16000, segments, speaker_turns=active_turns)
                if windows and on_recovery:
                    on_recovery()
                additions = []
                for start, end in windows:
                    first = round(start * 16000)
                    additions.extend(recognize(samples[first : round(end * 16000)], first / 16000, retry=True))
                segments = merge_recovered(segments, additions, windows)
            if on_checkpoint and not transcription_complete:
                on_checkpoint(segments, language, True)
            if not segments:
                raise ValueError("Não foi reconhecida fala. Confira o arquivo e o idioma.")
            if return_segments:
                return (segments, language) if return_language else segments
            if not save_record:
                return " ".join(segment["text"] for segment in segments)
            return self.store_transcript(
                {
                    "source": source,
                    "name": re.sub(r"^[0-9a-f]{32}-", "", Path(source).name),
                    "language": language,
                    "model": model_id,
                    "segments": segments,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        finally:
            self._operation.release()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def translate_transcript(self, identifier, source_language, target_language):
        if source_language not in LANGUAGES or target_language not in LANGUAGES or source_language == target_language:
            raise ValueError("Escolha idiomas de origem e destino diferentes.")
        record = self.transcript(identifier)
        translated = self.translate_segments(record["segments"], source_language, target_language)
        return self.store_transcript(
            {
                "source": record["source"],
                "name": record["name"] + " · " + target_language,
                "language": target_language,
                "model": "facebook/nllb-200-distilled-600M",
                "segments": translated,
                "translated_from": identifier,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    def translate_srt_file(self, source, source_language, target_language):
        if source_language not in LANGUAGES or target_language not in LANGUAGES or source_language == target_language:
            raise ValueError("Escolha idiomas de origem e destino diferentes.")
        source = self.managed_upload(source)
        try:
            content = source.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            raise ValueError("Não foi possível ler o arquivo SRT. Confira a codificação e tente novamente.") from None

        def seconds(groups):
            hours, minutes, whole, milliseconds = map(int, groups)
            return hours * 3600 + minutes * 60 + whole + milliseconds / 1000

        cues = []
        for block in re.split(r"\n\s*\n", content.strip()):
            match = SRT_TIMING.search(block)
            if not match:
                continue
            start = seconds(match.groups()[:4])
            end = seconds(match.groups()[4:])
            text = block[match.end() :].partition("\n")[2].strip()
            if text and end > start:
                cues.append({"start": start, "end": end, "text": text})
        if not cues:
            raise ValueError("Não foi possível ler as legendas SRT.")

        translated = self.translate_segments(cues, source_language, target_language)
        output = self.outputs / f"{uuid4().hex}-{target_language}.srt"
        output.write_text(subtitles(translated), encoding="utf-8")
        return str(output)

    def translate_segments(self, segments, source_language, target_language):
        if source_language not in LANGUAGES or target_language not in LANGUAGES or source_language == target_language:
            raise ValueError("Escolha idiomas de origem e destino diferentes.")
        if not self._operation.acquire(blocking=False):
            raise ValueError("Aguarde a operação em execução.")
        try:
            self._release_speech_model()
            translator = getattr(self, "_translation_factory", None)
            if translator is None:
                from transformers import AutoModelForSeq2SeqLM, NllbTokenizerFast

                offline = bool(self.read().get("offline", False))
                model_id = "facebook/nllb-200-distilled-600M"
                tokenizer = NllbTokenizerFast.from_pretrained(
                    model_id, src_lang=LANGUAGES[source_language], local_files_only=offline
                )
                model = AutoModelForSeq2SeqLM.from_pretrained(model_id, local_files_only=offline)
                if torch.cuda.is_available() and self.read()["settings"]["device"] != "cpu":
                    model.to("cuda")

                def translator(text):
                    inputs = tokenizer(text, return_tensors="pt", truncation=False).to(model.device)
                    if inputs["input_ids"].shape[1] > 512:
                        raise ValueError("Um trecho excede o limite do tradutor. Divida-o antes de traduzir.")
                    with torch.inference_mode():
                        output = model.generate(
                            **inputs,
                            forced_bos_token_id=tokenizer.convert_tokens_to_ids(LANGUAGES[target_language]),
                            max_new_tokens=512,
                        )
                    return tokenizer.batch_decode(output, skip_special_tokens=True)[0]

            return [{**segment, "text": translator(segment["text"])} for segment in segments]
        finally:
            self._operation.release()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def set_offline(self, enabled):
        with self._storage:
            data = self.read()
            data["offline"] = bool(enabled)
            self.write(data)

    def process_audio(self, source, effect, output_format="wav"):
        allowed = {
            "normalize": "loudnorm=I=-16:TP=-1.5:LRA=11",
            "noise": "afftdn=nr=12",
            "silence": "silenceremove=start_periods=1:start_duration=0.1:start_threshold=-45dB:stop_periods=-1:stop_duration=0.4:stop_threshold=-45dB",
            "none": "anull",
        }
        if effect not in allowed or output_format not in ("wav", "mp3"):
            raise ValueError("Escolha um efeito e um formato válidos.")
        source = self.managed_upload(source)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise ValueError("Instale o FFmpeg e adicione-o ao PATH para usar esta ferramenta.")
        output = self.outputs / (uuid4().hex + "." + output_format)
        try:
            result = subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-y",
                    *local_audio_input(source),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-af",
                    allowed[effect],
                    *(["-c:a", "libmp3lame", "-q:a", "2"] if output_format == "mp3" else ["-c:a", "pcm_s16le"]),
                    str(output),
                ],
                capture_output=True,
                text=True,
                timeout=180,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            output.unlink(missing_ok=True)
            raise ValueError(
                "Não foi possível processar o áudio. Confira o formato e a instalação do FFmpeg."
            ) from error
        if result.returncode != 0:
            output.unlink(missing_ok=True)
            raise ValueError("Não foi possível processar o áudio. Confira o formato e a instalação do FFmpeg.")
        with self._storage:
            data = self.read()
            data.setdefault("processed_audio", []).insert(
                0,
                {
                    "path": str(output),
                    "effect": effect,
                    "format": output_format,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            self.write(data)
        return str(output)
