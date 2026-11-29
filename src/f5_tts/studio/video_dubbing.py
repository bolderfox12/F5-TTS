"""Transcribe, translate and replace the soundtrack of an uploaded video."""

import hashlib
import html
import json
import logging
import math
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from uuid import uuid4

import numpy as np
import soundfile as sf

from f5_tts.studio import chatterbox_backend as chatterbox
from f5_tts.studio import qwen3_tts_backend as qwen3_tts
from f5_tts.studio.demucs_backend import separate_track
from f5_tts.studio.dubbing_transcript import anomalous_duration, repeated_text, spoken_weight, transcript_warnings
from f5_tts.studio.local_tools import LANGUAGES, subtitles
from f5_tts.studio.script_review import transcribe_gemini_dialogue, translate_gemini_dialogue
from f5_tts.studio.transcription_gaps import merge_recovered, recovery_windows, turns_to_speech_windows
from f5_tts.studio.video_probe import VIDEO_INPUT, video_duration
from f5_tts.studio.vocal_profiles import estimate_profile, estimate_samples, keep_distinct_profiles


VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm")
VIDEO_LIMIT = 500_000_000
GEMINI_TRANSCRIPTION = "gemini"
GEMINI_AUDIO_LIMIT = 14_000_000
DUB_SAMPLE_RATE = 24000
SYNC_REVIEW_SPEED = 1.30
SUBTITLE_TIMING = re.compile(
    r"(?P<start>(?:\d{1,3}:)?\d{2}:\d{2}[,.]\d{3})\s*-->\s*"
    # Optional WebVTT cue settings stay on the timestamp line. Do not let
    # `\s` consume the line break and swallow the first subtitle line.
    r"(?P<end>(?:\d{1,3}:)?\d{2}:\d{2}[,.]\d{3})(?:[ \t]+[^\r\n]*)?"
)


def parse_subtitle_file(path):
    """Read timed text from an SRT or WebVTT file into dubbing cues."""
    path = Path(path)
    if path.suffix.lower() not in {".srt", ".vtt"}:
        raise ValueError("Envie uma legenda no formato SRT ou VTT.")
    try:
        content = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        content = path.read_text(encoding="latin-1")

    def to_seconds(value):
        hours_or_minutes, *rest = value.replace(",", ".").split(":")
        if len(rest) == 2:
            hours = int(hours_or_minutes)
            minutes = int(rest[0])
            seconds = float(rest[1])
        else:
            hours = 0
            minutes = int(hours_or_minutes)
            seconds = float(rest[0])
        return hours * 3600 + minutes * 60 + seconds

    cues = []
    for block in re.split(r"\r?\n\s*\r?\n", content.strip()):
        match = SUBTITLE_TIMING.search(block)
        if not match:
            continue
        start, end = to_seconds(match.group("start")), to_seconds(match.group("end"))
        text = block[match.end() :]
        text = re.sub(r"<[^>]*>", "", text)
        text = html.unescape(text).strip()
        text = re.sub(r"\s*\r?\n\s*", " ", text)
        if text and math.isfinite(start) and math.isfinite(end) and end > start:
            cues.append({"start": start, "end": end, "text": text})
    if not cues:
        raise ValueError("Não encontrei falas com tempos válidos nessa legenda SRT/VTT.")
    return sorted(cues, key=lambda row: (row["start"], row["end"]))


def _convert(ffmpeg, *arguments, cwd=None, cancel_event=None):
    from f5_tts.studio.chatterbox_backend import SynthesisCancelled

    command = [ffmpeg, "-nostdin", "-loglevel", "error", "-y", *map(str, arguments)]
    try:
        if cancel_event is None:
            subprocess.run(command, check=True, capture_output=True, timeout=1800, cwd=cwd)
        else:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd)
            while True:
                if cancel_event.is_set():
                    process.kill()
                    process.communicate()
                    raise SynthesisCancelled
                try:
                    _, stderr = process.communicate(timeout=0.25)
                    if process.returncode:
                        raise subprocess.CalledProcessError(process.returncode, command, stderr=stderr)
                    break
                except subprocess.TimeoutExpired:
                    continue
    except subprocess.CalledProcessError as error:
        logging.getLogger(__name__).error("FFmpeg: %s", error.stderr.decode(errors="replace"))
        raise ValueError("Não foi possível processar o vídeo ou a faixa de áudio com FFmpeg.") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError("O processamento do vídeo excedeu o tempo limite.") from error


def _speech_bounds(clip):
    samples, rate = sf.read(clip, dtype="float32", always_2d=True)
    envelope = np.max(np.abs(samples), axis=1)
    peak = float(envelope.max(initial=0))
    if not np.isfinite(peak) or peak < 0.0001:
        raise ValueError("Um trecho da dublagem foi gerado sem fala audível.")
    active = np.flatnonzero(envelope >= peak * 0.012)
    margin = round(rate * 0.045)
    first = max(0, active[0] - margin)
    last = min(len(samples), active[-1] + 1 + margin)
    return first / rate, last / rate


def _assemble_track(ffmpeg, segments, clips, directory, duration, *, treat_audio):
    track = directory / "dub.wav"
    aligned = []
    filters, inputs, tracks = [], [], []
    for index, (segment, clip) in enumerate(zip(segments, clips, strict=True)):
        start, end = float(segment["start"]), min(float(segment["end"]), duration)
        window = end - start
        if start < 0 or window <= 0:
            raise ValueError("Revise os tempos do roteiro antes de gerar a dublagem.")
        head, tail = _speech_bounds(clip)
        speech_duration = tail - head
        speed = max(1, speech_duration / window)
        aligned.append({**segment, "start": start, "end": end, "speed": speed})
        chain = [f"atrim=start={head:.8f}:end={tail:.8f}", "asetpts=PTS-STARTPTS"]
        if treat_audio:
            chain.extend(("highpass=f=75", "acompressor=threshold=0.125:ratio=2:attack=12:release=120"))
        while speed > 2:
            chain.append("atempo=2")
            speed /= 2
        if speed > 1:
            chain.append(f"atempo={speed:.8f}")
        fade = min(0.008, window / 4)
        chain.extend(
            (
                f"afade=t=in:d={fade:.8f}",
                f"afade=t=out:st={max(0, window - fade):.8f}:d={fade:.8f}",
                f"adelay={round(start * 1000)}:all=1",
            )
        )
        inputs.extend(("-i", clip))
        filters.append(f"[{index}:a]{','.join(chain)}[v{index}]")
        tracks.append(f"[v{index}]")
    filters.append(f"{''.join(tracks)}amix=inputs={len(tracks)}:normalize=0:dropout_transition=0,apad[mix]")
    graph = directory / "dialogue-mix.txt"
    graph.write_text(";\n".join(filters), encoding="utf-8")
    _convert(
        ffmpeg,
        "-filter_complex_threads",
        2,
        *inputs,
        "-filter_complex_script",
        graph,
        "-map",
        "[mix]",
        "-t",
        duration,
        "-ac",
        1,
        "-ar",
        DUB_SAMPLE_RATE,
        "-c:a",
        "pcm_s16le",
        track,
    )
    return track, aligned


def _tools(service):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("Instale o FFmpeg para dublar vídeos.")
    python = chatterbox.chatterbox_python(service.home)
    if not python.is_file():
        raise ValueError("Instale o ambiente do Chatterbox seguindo o guia do Studio.")
    return ffmpeg, python


def _assign_speakers(embeddings, segments, speaker_count=None, *, profiles=None):
    vectors = np.array(embeddings, dtype=float)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
    # Longer clips establish speaker identities before short replies are assigned.
    durations = [segment["end"] - segment["start"] for segment in segments]
    order = sorted(range(len(segments)), key=durations.__getitem__, reverse=True)
    if speaker_count is not None:
        from scipy.cluster.hierarchy import cut_tree, linkage
        from scipy.spatial.distance import squareform

        count = min(speaker_count, len(order))
        if count == 1:
            return [1] * len(segments)
        anchors = order[: max(count, sum(duration >= 1 for duration in durations))]
        if profiles:
            for profile in ("masculine", "feminine"):
                match = next((index for index in order if profiles[index] == profile), None)
                if match is not None and match not in anchors:
                    anchors.append(match)
        anchor_vectors = vectors[anchors]
        distances = np.clip(1 - anchor_vectors @ anchor_vectors.T, 0, 2)
        if profiles:
            known = np.array([profiles[index] for index in anchors])
            distances += 3 * ((known[:, None] != known) & (known[:, None] != "unknown") & (known != "unknown"))
        np.fill_diagonal(distances, 0)
        tree = linkage(squareform(distances, checks=False), method="average")
        anchor_labels = cut_tree(tree, n_clusters=count).ravel()
        centers = np.stack([anchor_vectors[anchor_labels == label].mean(axis=0) for label in range(count)])
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
        labels = (vectors @ centers.T).argmax(axis=1).tolist()
        for index, label in zip(anchors, anchor_labels, strict=True):
            labels[index] = int(label)
        ordered = {label: index for index, label in enumerate(dict.fromkeys(labels), 1)}
        return [ordered[label] for label in labels]

    groups = []
    labels = [0] * len(segments)
    for index in order:
        vector = vectors[index]
        similarities = [float(vector @ (group / max(np.linalg.norm(group), 1e-8))) for group in groups]
        match = int(np.argmax(similarities)) if similarities else 0
        if not groups or (durations[index] >= 1 and similarities[match] < 0.72):
            match = len(groups)
            groups.append(vector.copy())
        elif durations[index] >= 1:
            groups[match] += vector
        labels[index] = match + 1
    ordered = {label: index for index, label in enumerate(dict.fromkeys(labels), 1)}
    return [ordered[label] for label in labels]


def _extract_original_audio(ffmpeg, source, audio, *, cancel_event=None):
    _convert(
        ffmpeg,
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "mov,matroska,webm",
        "-i",
        source,
        "-map",
        "0:a:0",
        "-af",
        "aresample=async=1:first_pts=0",
        "-vn",
        "-ac",
        1,
        "-ar",
        16000,
        audio,
        cancel_event=cancel_event,
    )


def dubbing_stems(service, ffmpeg, source, *, report=None, cancel_event=None):
    source = Path(source).resolve()
    roots = (service.uploads.resolve(), service.outputs.resolve())
    if not source.is_file() or not any(source.is_relative_to(root) for root in roots):
        raise ValueError("Escolha um vídeo enviado ou gerado neste Studio.")
    info = source.stat()
    key = hashlib.sha256(f"{source}:{info.st_size}:{info.st_mtime_ns}".encode()).hexdigest()
    cache = service.outputs / "dubbing-stems" / key
    vocals, background = cache / "vocals.wav", cache / "no_vocals.wav"
    if vocals.is_file() and background.is_file():
        try:
            valid_cache = all(sf.info(path).frames > 0 for path in (vocals, background))
        except (OSError, RuntimeError, sf.SoundFileError):
            valid_cache = False
        if valid_cache:
            if report:
                report(0.14, "Reutilizando a voz e o fundo já separados…")
            return vocals, background
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="demucs-", dir=cache.parent) as temp:
        work = Path(temp)
        track = work / "source.wav"
        _convert(
            ffmpeg,
            *VIDEO_INPUT,
            "-i",
            source,
            "-map",
            "0:a:0",
            "-af",
            "aresample=async=1:first_pts=0",
            "-ar",
            44100,
            "-ac",
            2,
            track,
            cancel_event=cancel_event,
        )
        try:
            track_info = sf.info(track)
        except (OSError, RuntimeError, sf.SoundFileError) as error:
            raise ValueError("Não foi possível ler o áudio extraído do vídeo para separá-lo.") from error
        if track_info.frames == 0 or track_info.samplerate <= 0 or track_info.channels == 0:
            raise ValueError("O vídeo não forneceu amostras de áudio para separar voz, música e efeitos.")
        separated = separate_track(service, track, work, report=report, cancel_event=cancel_event)
        cache.mkdir(exist_ok=True)
        separated[0].replace(vocals)
        separated[1].replace(background)
    return vocals, background


def check_vocal_profiles(service, source, segments, *, on_progress=None, cancel_event=None):
    from f5_tts.studio.chatterbox_backend import SynthesisCancelled

    source = service.managed_upload(source)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("Instale o FFmpeg para conferir o áudio original.")
    results = []
    with tempfile.TemporaryDirectory(prefix="f5-vocal-check-") as folder:
        path = Path(folder) / "original.wav"
        _extract_original_audio(ffmpeg, source, path, cancel_event=cancel_event)
        with sf.SoundFile(path) as audio:
            rate = audio.samplerate
            duration = audio.frames / rate
            for index, row in enumerate(segments, 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise SynthesisCancelled
                start, end = row["start"], row["end"]
                profile = "unknown"
                if start is not None and end is not None and 0 <= start < end <= duration + 0.001:
                    first = round(start * rate)
                    remaining = min(audio.frames, round(end * rate)) - first
                    audio.seek(first)
                    detected = set()
                    while remaining >= rate // 3 and len(detected) < 2:
                        if cancel_event is not None and cancel_event.is_set():
                            raise SynthesisCancelled
                        frames = min(4 * rate, remaining)
                        samples = audio.read(frames, dtype="float32")
                        remaining -= frames
                        estimate = estimate_samples(samples, rate)
                        if estimate != "unknown":
                            detected.add(estimate)
                    if len(detected) == 1:
                        profile = detected.pop()
                results.append({"start": start, "end": end, "profile": profile})
                if on_progress:
                    on_progress(
                        index / len(segments), "Conferindo fala {done} de {total}…", done=index, total=len(segments)
                    )
    return results


def _normalize_diarization_turns(turns):
    labels_by_time = {}
    normalized = []
    for turn in sorted(turns, key=lambda row: (row["start"], row["end"])):
        label = turn.get("speaker")
        if label is None:
            continue
        labels_by_time.setdefault(label, len(labels_by_time) + 1)
        normalized.append({**turn, "speaker": labels_by_time[label]})
    return normalized


def assign_speakers_from_turns(segments, turns, *, offset=0.0):
    """Assign speaker and overlap flags from diarization turns without deleting unmatched lines."""
    if not turns:
        return segments
    shifted = [
        {"start": float(turn["start"]) + offset, "end": float(turn["end"]) + offset, "speaker": turn["speaker"]}
        for turn in turns
        if turn.get("speaker") is not None
    ]
    if not shifted:
        return segments
    for segment in segments:
        start, end = segment.get("start"), segment.get("end")
        if start is None or end is None:
            segment.setdefault("speaker", shifted[0]["speaker"])
            segment.setdefault("overlap", False)
            continue
        coverage = {}
        for turn in shifted:
            shared = min(end, turn["end"]) - max(start, turn["start"])
            if shared > 0:
                speaker = turn["speaker"]
                coverage[speaker] = coverage.get(speaker, 0.0) + shared
        if coverage:
            winner = max(coverage, key=coverage.get)
            line_len = max(0.05, end - start)
            overlap = any(
                speaker != winner and shared > 0.12 and shared / line_len >= 0.12
                for speaker, shared in coverage.items()
            )
            segment["speaker"] = winner
            segment["overlap"] = overlap
        else:
            nearest = min(
                shifted,
                key=lambda turn: max(0.0, start - turn["end"], turn["start"] - end),
            )
            segment["speaker"] = nearest["speaker"]
            segment["overlap"] = False
    return segments


def analyze_video(
    service,
    source,
    source_language,
    model_id,
    *,
    gemini_key="",
    on_progress=None,
    recover_missing=False,
    speaker_count=None,
    separate_vocals=False,
    time_range=None,
    use_sortformer=False,
    hf_token="",
    cancel_event=None,
    return_language=False,
):
    from f5_tts.studio.chatterbox_backend import SynthesisCancelled

    def report(value, message):
        if cancel_event is not None and cancel_event.is_set():
            raise SynthesisCancelled
        if on_progress:
            on_progress(value, message)

    source = service.managed_upload(source)
    if source.suffix.lower() not in VIDEO_EXTENSIONS or source.stat().st_size > VIDEO_LIMIT:
        raise ValueError("Envie um vídeo MP4, MOV, MKV ou WebM de até 500 MB.")
    detect_language = source_language in {"", "auto"}
    if not detect_language and source_language not in LANGUAGES:
        raise ValueError("Idioma não suportado pelo seletor.")
    if speaker_count is not None and (type(speaker_count) is not int or speaker_count < 1):
        raise ValueError("Informe um número inteiro de vozes ou deixe a quantidade em branco.")
    offset = 0.0
    selected_duration = None
    if time_range is not None:
        try:
            offset, selected_end = map(float, time_range)
        except (TypeError, ValueError) as error:
            raise ValueError("Selecione um intervalo válido na linha do tempo.") from error
        duration = video_duration(source)
        if not math.isfinite(offset) or not math.isfinite(selected_end) or not 0 <= offset < selected_end <= duration:
            raise ValueError("O intervalo selecionado precisa estar dentro da duração do vídeo.")
        selected_duration = selected_end - offset
    use_gemini = model_id == GEMINI_TRANSCRIPTION
    transcription_checkpoint = None
    audio_checkpoint = None
    resume_state = None
    if use_gemini:
        if service.read().get("offline"):
            raise ValueError("O modo offline está ativo. Desative-o para transcrever com Gemini.")
        gemini_key = gemini_key.strip() or service.review_api_key("gemini")
        if not gemini_key:
            raise ValueError("Informe a chave da API do provedor escolhido.")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise ValueError("Instale o FFmpeg para dublar vídeos.")
        python = chatterbox.chatterbox_python(service.home) if speaker_count is not None else None
    elif use_sortformer:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise ValueError("Instale o FFmpeg para dublar vídeos.")
        python = None
    else:
        ffmpeg, python = _tools(service)
    if not use_gemini:
        checkpoint_identity = {
            "source": str(source.resolve()),
            "size": source.stat().st_size,
            "mtime_ns": source.stat().st_mtime_ns,
            "language": source_language,
            "model": model_id,
            "time_range": list(time_range) if time_range else None,
            "recover_missing": bool(recover_missing),
            "separate_vocals": bool(separate_vocals),
            "use_sortformer": bool(use_sortformer),
        }
        checkpoint_key = hashlib.sha256(json.dumps(checkpoint_identity, sort_keys=True).encode("utf-8")).hexdigest()
        checkpoint_dir = service.home / "dubbing-analysis-checkpoints"
        transcription_checkpoint = checkpoint_dir / f"{checkpoint_key}.json"
        audio_checkpoint = checkpoint_dir / f"{checkpoint_key}-audio.wav"
        try:
            cached = json.loads(transcription_checkpoint.read_text(encoding="utf-8"))
            if cached.get("identity") == checkpoint_identity and cached.get("segments"):
                resume_state = cached
        except (OSError, ValueError, TypeError):
            resume_state = None

        if resume_state:
            report(
                0.62 if not resume_state.get("complete") else 0.65,
                "Retomando a revisão de intervalos do último ponto salvo…"
                if not resume_state.get("complete")
                else "Reutilizando a transcrição salva…",
            )

        def save_transcription_checkpoint(segments, language, complete):
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "identity": checkpoint_identity,
                "language": language,
                "segments": segments,
                "complete": complete,
            }
            temporary_checkpoint = transcription_checkpoint.with_suffix(".tmp")
            temporary_checkpoint.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            temporary_checkpoint.replace(transcription_checkpoint)

    directory = Path(tempfile.mkdtemp(prefix="dublagem-", dir=service.uploads))
    try:
        report(0.08, "Extraindo áudio do vídeo…")
        audio = directory / "original.wav"
        if audio_checkpoint is not None and audio_checkpoint.is_file():
            shutil.copy2(audio_checkpoint, audio)
            report(0.12, "Reutilizando o áudio já extraído; pulando novamente a separação…")
            if separate_vocals and use_sortformer:
                diarization_source = directory / "original-for-diarization.wav"
                _extract_original_audio(ffmpeg, source, diarization_source, cancel_event=cancel_event)
            else:
                diarization_source = audio
        elif separate_vocals:
            vocals, _ = dubbing_stems(service, ffmpeg, source, report=report, cancel_event=cancel_event)
            _convert(
                ffmpeg,
                "-protocol_whitelist",
                "file",
                "-i",
                vocals,
                "-ac",
                1,
                "-ar",
                16000,
                audio,
                cancel_event=cancel_event,
            )
            diarization_source = directory / "original-for-diarization.wav"
            if use_sortformer:
                # Demucs' vocal stem can be sparse or nearly empty in noisy scenes;
                # keep clean vocals for ASR, but diarize the original mix.
                _extract_original_audio(ffmpeg, source, diarization_source, cancel_event=cancel_event)
            else:
                diarization_source = audio
        else:
            _extract_original_audio(ffmpeg, source, audio, cancel_event=cancel_event)
            diarization_source = audio
        if audio_checkpoint is not None and not audio_checkpoint.exists():
            audio_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(audio, audio_checkpoint)
        analysis_audio = audio
        diarization_audio = diarization_source
        if time_range is not None:
            analysis_audio = directory / "selected.wav"
            _convert(
                ffmpeg,
                "-ss",
                f"{offset:.6f}",
                "-i",
                audio,
                "-t",
                f"{selected_duration:.6f}",
                "-ac",
                1,
                "-ar",
                16000,
                analysis_audio,
                cancel_event=cancel_event,
            )
            if use_sortformer and separate_vocals:
                diarization_audio = directory / "selected-original-for-diarization.wav"
                _convert(
                    ffmpeg,
                    "-ss",
                    f"{offset:.6f}",
                    "-i",
                    diarization_source,
                    "-t",
                    f"{selected_duration:.6f}",
                    "-ac",
                    1,
                    "-ar",
                    16000,
                    diarization_audio,
                    cancel_event=cancel_event,
                )
            else:
                diarization_audio = analysis_audio
        diarization_turns = []
        if use_sortformer and not use_gemini:
            from f5_tts.studio.sortformer_diarization import analyze as analyze_sortformer

            diarization_turns = _normalize_diarization_turns(
                analyze_sortformer(
                    service.home,
                    diarization_audio,
                    hf_token,
                    report=lambda value, message: report(0.14 + 0.22 * value, message),
                    cancel_event=cancel_event,
                )
            )
        if use_gemini:
            report(0.30, "Preparando o áudio para o Gemini…")
            compressed = directory / "gemini.mp3"
            _convert(
                ffmpeg, "-i", analysis_audio, "-c:a", "libmp3lame", "-b:a", "48k", compressed, cancel_event=cancel_event
            )
            if compressed.stat().st_size > GEMINI_AUDIO_LIMIT:
                raise ValueError("O áudio excede o limite do Gemini nesta tela. Use um trecho menor ou o Whisper.")
            with wave.open(str(analysis_audio), "rb") as speech:
                duration = speech.getnframes() / speech.getframerate()
            report(0.45, "Aguardando transcrição e personagens do Gemini…")
            encoded = compressed.read_bytes()
            transcript_result = transcribe_gemini_dialogue(
                encoded,
                duration,
                source_language,
                gemini_key,
                allow_empty=recover_missing,
                speaker_count=speaker_count,
                return_language=detect_language,
            )
            if detect_language:
                segments, source_language = transcript_result
            else:
                segments = transcript_result
            if recover_missing:
                samples, rate = sf.read(analysis_audio, dtype="float32")
                windows = recovery_windows(samples, rate, segments)
                if windows:
                    report(0.62, "Revisando intervalos sem transcrição…")
                    try:
                        additions = transcribe_gemini_dialogue(
                            encoded,
                            duration,
                            source_language,
                            gemini_key,
                            recovery=(windows, segments),
                            speaker_count=speaker_count,
                        )
                        segments = merge_recovered(segments, additions, windows)
                    except ValueError:
                        logging.getLogger(__name__).warning("Gemini gap recovery failed", exc_info=True)
            compressed.unlink()
            if not segments:
                raise ValueError("Não foi reconhecida fala. Confira o arquivo e o idioma.")
            if use_sortformer:
                from f5_tts.studio.sortformer_diarization import analyze as analyze_sortformer

                diarization_turns = _normalize_diarization_turns(
                    analyze_sortformer(
                        service.home,
                        diarization_audio,
                        hf_token,
                        report=lambda value, message: report(0.48 + 0.35 * value, message),
                        cancel_event=cancel_event,
                    )
                )
                assign_speakers_from_turns(segments, diarization_turns)
        else:
            report(0.38, "Transcrevendo com Whisper…")
            speech_windows = None
            if diarization_turns:
                speech_windows = turns_to_speech_windows(diarization_turns, sf.info(analysis_audio).duration)
            transcript_kwargs = {
                "save_record": False,
                "return_segments": True,
                "recover_missing": recover_missing,
                "on_recovery": lambda: report(0.62, "Revisando intervalos sem transcrição…"),
                "short_lines": True,
                "on_review": lambda: report(0.55, "Rechecando falas com palavras repetidas…"),
                "cancel_event": cancel_event,
                "return_language": True,
                "resume_state": resume_state,
                "on_checkpoint": save_transcription_checkpoint,
            }
            if diarization_turns:
                transcript_kwargs["speech_windows"] = speech_windows
                transcript_kwargs["speaker_turns"] = diarization_turns
            transcript_result = service._transcribe_audio(
                str(analysis_audio),
                source_language,
                model_id,
                **transcript_kwargs,
            )
            if isinstance(transcript_result, tuple) and len(transcript_result) == 2:
                segments, source_language = transcript_result
            else:
                segments = transcript_result
            if diarization_turns and any(row.get("speaker") is None for row in segments):
                assign_speakers_from_turns(segments, diarization_turns)
        if offset:
            segments = [{**row, "start": row["start"] + offset, "end": row["end"] + offset} for row in segments]
            diarization_turns = [
                {**row, "start": row["start"] + offset, "end": row["end"] + offset} for row in diarization_turns
            ]
        report(0.65, "Conferindo repetições e trechos silenciosos…")
        warnings = transcript_warnings(segments)
        segments = [row for row, warning in zip(segments, warnings, strict=True) if warning != "duplicate"]
        with sf.SoundFile(audio) as speech:
            audible = []
            for row in segments:
                first = min(speech.frames, max(0, round(row["start"] * speech.samplerate)))
                last = min(speech.frames, round(row["end"] * speech.samplerate))
                speech.seek(first)
                samples = speech.read(max(0, last - first), dtype="float32")
                if samples.size and np.any(np.abs(samples) >= 0.0003):
                    audible.append(row)
        segments = audible
        if not segments:
            raise ValueError("Não foi reconhecida fala no áudio original.")
        report(0.72, "Extraindo referências limpas de voz…")
        references = []
        with wave.open(str(audio), "rb") as speech:
            rate = speech.getframerate()
            for index, segment in enumerate(segments):
                if segment.get("overlap"):
                    references.append(None)
                    continue
                sample = directory / f"fala-{index + 1}.wav"
                speech.setpos(round(segment["start"] * rate))
                length = min(12, segment["end"] - segment["start"])
                frames = speech.readframes(max(1, round(length * rate)))
                with wave.open(str(sample), "wb") as output:
                    output.setparams(speech.getparams())
                    output.writeframes(frames.ljust(rate * speech.getsampwidth(), b"\0"))
                references.append(sample)
        report(0.82, "Analisando os perfis vocais…")
        profiles = [estimate_profile(sample) if sample is not None else "unknown" for sample in references]
        if use_gemini:
            labels = [segment["speaker"] for segment in segments]
        elif use_sortformer:
            labels = [segment["speaker"] for segment in segments]
        if not use_sortformer and (not use_gemini or (python is not None and python.is_file())):
            report(0.88, "Identificando personagens pelas vozes…")
            try:
                embeddings = chatterbox.identify_voices(
                    python,
                    references,
                    directory / "vozes.json",
                    offline=bool(service.read().get("offline")),
                )
                labels = _assign_speakers(embeddings, segments, speaker_count, profiles=profiles)
            except (OSError, ValueError):
                if not use_gemini:
                    raise
                logging.getLogger(__name__).warning("Local voice separation unavailable", exc_info=True)
    except Exception:
        shutil.rmtree(directory)
        raise
    report(0.97, "Preparando os cartões de fala…")
    if not use_sortformer:
        labels = keep_distinct_profiles(labels, profiles, [segment["end"] - segment["start"] for segment in segments])
    output = [
        {**segment, "speaker": label, "reference": sample, "vocal_profile": profile}
        for segment, label, sample, profile in zip(segments, labels, references, profiles, strict=True)
    ]
    for temporary in (audio, directory / "vozes.json"):
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
    if transcription_checkpoint is not None:
        transcription_checkpoint.unlink(missing_ok=True)
    if audio_checkpoint is not None:
        audio_checkpoint.unlink(missing_ok=True)
    return (output, source_language) if return_language else output


def analyze_subtitle_file(
    service,
    source,
    subtitle_path,
    *,
    speaker_count=None,
    separate_vocals=False,
    use_sortformer=False,
    hf_token="",
    time_range=None,
    on_progress=None,
    cancel_event=None,
):
    """Create dubbing rows from subtitle timings, without transcribing the audio."""
    from f5_tts.studio.chatterbox_backend import SynthesisCancelled

    def report(value, message):
        if cancel_event is not None and cancel_event.is_set():
            raise SynthesisCancelled
        if on_progress:
            on_progress(value, message)

    source = service.managed_upload(source)
    subtitle_path = Path(subtitle_path).resolve()
    if not subtitle_path.is_relative_to(service.uploads.resolve()):
        raise ValueError("O arquivo de legenda precisa ser enviado por esta tela.")
    if subtitle_path.stat().st_size > 15_000_000:
        raise ValueError("O arquivo de legenda excede o limite de 15 MB.")
    cues = parse_subtitle_file(subtitle_path)
    duration = video_duration(source)
    offset = 0.0
    if time_range is not None:
        try:
            offset, selected_end = map(float, time_range)
        except (TypeError, ValueError) as error:
            raise ValueError("Selecione um intervalo válido na linha do tempo.") from error
        if not math.isfinite(offset) or not math.isfinite(selected_end) or not 0 <= offset < selected_end <= duration:
            raise ValueError("O intervalo selecionado precisa estar dentro da duração do vídeo.")
        cues = [
            {**cue, "start": max(cue["start"], offset), "end": min(cue["end"], selected_end)}
            for cue in cues
            if cue["end"] > offset and cue["start"] < selected_end
        ]
    cues = [
        {**cue, "start": max(0.0, cue["start"]), "end": min(duration, cue["end"])}
        for cue in cues
        if cue["start"] < duration
    ]
    cues = [cue for cue in cues if cue["end"] > cue["start"]]
    if not cues:
        raise ValueError("Não há falas da legenda dentro do trecho selecionado.")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("Instale o FFmpeg para usar a legenda na dublagem.")
    work = Path(tempfile.mkdtemp(prefix="dublagem-legenda-", dir=service.uploads))
    reference_dir = service.uploads / "dubbing-references"
    references = []
    try:
        report(0.05, "Preparando áudio de referência das falas…")
        if separate_vocals:
            vocals, _ = dubbing_stems(service, ffmpeg, source, report=report, cancel_event=cancel_event)
            reference_audio = work / "vocal-reference.wav"
            _convert(ffmpeg, "-i", vocals, "-ac", 1, "-ar", 16000, reference_audio, cancel_event=cancel_event)
        else:
            reference_audio = work / "original.wav"
            _extract_original_audio(ffmpeg, source, reference_audio, cancel_event=cancel_event)

        sample_rate = 16000
        with sf.SoundFile(reference_audio) as audio:
            sample_rate = audio.samplerate
            for index, cue in enumerate(cues, 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise SynthesisCancelled
                start = max(0.0, cue["start"] - 0.12)
                end = min(audio.frames / sample_rate, cue["end"] + 0.16, start + 12.0)
                if end - start < 0.55:
                    center = (cue["start"] + cue["end"]) / 2
                    start = max(0.0, center - 0.35)
                    end = min(audio.frames / sample_rate, start + 0.7)
                first = min(audio.frames, max(0, round(start * sample_rate)))
                last = min(audio.frames, max(first, round(end * sample_rate)))
                audio.seek(first)
                samples = audio.read(last - first, dtype="float32")
                if samples.size == 0:
                    references.append(None)
                    continue
                reference_dir.mkdir(parents=True, exist_ok=True)
                sample = reference_dir / f"{uuid4().hex}.wav"
                sf.write(sample, samples, sample_rate, subtype="PCM_16")
                references.append(sample)
                if on_progress:
                    on_progress(
                        0.10 + 0.30 * index / len(cues),
                        "Preparando referência {done} de {total}…",
                        done=index,
                        total=len(cues),
                    )

        profiles = [estimate_profile(path) if path is not None else "unknown" for path in references]
        labels = None
        overlaps = [False] * len(cues)
        if use_sortformer:
            report(0.42, "Identificando personagens pelo áudio original…")
            diar_audio = work / "original-for-diarization.wav"
            _extract_original_audio(ffmpeg, source, diar_audio, cancel_event=cancel_event)
            if time_range is not None:
                selected = work / "selected-for-diarization.wav"
                _convert(
                    ffmpeg,
                    "-ss",
                    f"{offset:.6f}",
                    "-i",
                    diar_audio,
                    "-t",
                    f"{selected_end - offset:.6f}",
                    "-ac",
                    1,
                    "-ar",
                    16000,
                    selected,
                    cancel_event=cancel_event,
                )
                diar_audio = selected
            from f5_tts.studio.sortformer_diarization import analyze as analyze_sortformer

            turns = _normalize_diarization_turns(
                analyze_sortformer(
                    service.home,
                    diar_audio,
                    hf_token,
                    report=lambda value, message: report(0.42 + 0.45 * value, message),
                    cancel_event=cancel_event,
                )
            )
            if turns:
                assigned = assign_speakers_from_turns([dict(cue) for cue in cues], turns, offset=offset)
                labels = [item["speaker"] for item in assigned]
                overlaps = [bool(item.get("overlap", False)) for item in assigned]

        if labels is None:
            valid_indices = [index for index, path in enumerate(references) if path is not None]
            if valid_indices:
                report(0.48, "Agrupando personagens pelas amostras de voz…")
                python = chatterbox.chatterbox_python(service.home)
                try:
                    embeddings = chatterbox.identify_voices(
                        python,
                        [references[index] for index in valid_indices],
                        work / "voice-embeddings.json",
                        offline=bool(service.read().get("offline")),
                    )
                    clustered = _assign_speakers(
                        embeddings,
                        [cues[index] for index in valid_indices],
                        speaker_count,
                        profiles=[profiles[index] for index in valid_indices],
                    )
                    labels = [1] * len(cues)
                    for index, speaker in zip(valid_indices, clustered, strict=True):
                        labels[index] = speaker
                except (OSError, ValueError):
                    logging.getLogger(__name__).warning("Subtitle voice clustering failed", exc_info=True)
            if labels is None:
                labels = [1] * len(cues)

        report(0.90, "Montando as falas com os tempos da legenda…")
        result = []
        for cue, speaker, reference, profile, overlap in zip(cues, labels, references, profiles, overlaps, strict=True):
            result.append(
                {
                    **cue,
                    "speaker": speaker,
                    "overlap": overlap,
                    "reference": reference,
                    "reference_duration": min(cue["end"] - cue["start"], 12.0),
                    "reference_transcript": cue["text"],
                    "vocal_profile": profile,
                }
            )
        report(0.98, "Legenda pronta para tradução e dublagem.")
        return result
    except Exception:
        for path in references:
            if path is not None:
                Path(path).unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)


def reanalyze_speakers_sortformer(
    service,
    source,
    segments,
    source_language,
    model_id,
    *,
    speaker_count=None,
    hf_token="",
    separate_vocals=False,
    time_range=None,
    on_progress=None,
    cancel_event=None,
):
    """Update speaker labels from diarization only; never transcribes or edits dialogue text."""

    source = service.managed_upload(source)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise ValueError("Instale o FFmpeg para analisar as vozes do vídeo.")
    directory = Path(tempfile.mkdtemp(prefix="diarizacao-", dir=service.uploads))
    try:
        audio = directory / "audio.wav"
        # Reanalysis follows the same source policy as a full run: diarize the
        # original mix, not Demucs' vocal-only stem.
        _extract_original_audio(ffmpeg, source, audio, cancel_event=cancel_event)
        offset = float(time_range[0]) if time_range else 0.0
        if time_range:
            selected = directory / "selected.wav"
            _convert(
                ffmpeg,
                "-ss",
                f"{offset:.6f}",
                "-i",
                audio,
                "-t",
                f"{float(time_range[1]) - offset:.6f}",
                "-ac",
                1,
                "-ar",
                16000,
                selected,
                cancel_event=cancel_event,
            )
            audio = selected
        from f5_tts.studio.sortformer_diarization import analyze as analyze_sortformer

        turns = _normalize_diarization_turns(
            analyze_sortformer(
                service.home,
                audio,
                hf_token,
                report=lambda value, message: on_progress(0.1 + 0.9 * value, message) if on_progress else None,
                cancel_event=cancel_event,
            )
        )
        for turn in turns:
            turn["start"] += offset
            turn["end"] += offset
        updates = []
        for index, row in enumerate(segments):
            if row.get("start") is None or row.get("end") is None:
                updates.append(
                    {
                        "index": index,
                        "speaker": row.get("speaker"),
                        "overlap": row.get("overlap", False),
                        "manual": True,
                    }
                )
                continue
            probe = [{"start": row["start"], "end": row["end"]}]
            assign_speakers_from_turns(probe, turns)
            winner = probe[0].get("speaker", row.get("speaker"))
            manual = bool(row.get("speaker_manual"))
            updates.append(
                {
                    "index": index,
                    "speaker": row.get("speaker") if manual else winner,
                    "overlap": bool(probe[0].get("overlap", False)),
                    "manual": manual,
                }
            )
        return updates
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _reference_score(row):
    """Score voice-cloning reference candidates, penalizing hallucinations and stretched clips."""
    duration = float(row.get("reference_duration") or ((row.get("end") or 0) - (row.get("start") or 0)))
    text = row.get("text", "")
    weight = spoken_weight(text)
    rate = weight / max(duration, 0.05)
    is_anomalous = anomalous_duration(row)
    is_repeated = repeated_text(text)
    is_recovered = bool(row.get("recovered"))
    good_duration = 2.5 <= duration <= 11.5
    good_density = 3.0 <= rate <= 28.0
    if not is_anomalous and not is_repeated and not is_recovered and good_duration and good_density:
        tier = 4
        # Prefer clean clips closest to ~7.5 s (rich timbre, safely under F5-TTS's 12 s transcript cap).
        preference = -abs(duration - 7.5)
    elif not is_anomalous and not is_repeated and not is_recovered and 1.0 <= duration <= 12.0:
        tier = 3
        preference = min(duration, 10.0)
    elif not is_anomalous and not is_repeated:
        tier = 2
        preference = min(duration, 10.0) - (2.0 if is_recovered else 0.0)
    elif not is_anomalous:
        tier = 1
        preference = min(duration, 10.0)
    else:
        tier = 0
        preference = -duration
    return (tier, preference)


def speaker_references(segments):
    references = {}
    for segment in sorted(
        (row for row in segments if not row.get("overlap") and row.get("reference")),
        key=lambda row: row.get("preferred_reference", False),
        reverse=True,
    ):
        speaker = segment["speaker"]
        current = references.get(speaker)
        if current is None or (
            not current.get("preferred_reference") and _reference_score(segment) > _reference_score(current)
        ):
            references[speaker] = segment
    return dict(sorted(references.items()))


def translate_dialogue(
    service, segments, source_language, target_language, *, provider="nllb", gemini_key="", timing_source=None
):
    if not segments or any(not segment["text"].strip() for segment in segments):
        raise ValueError("Preencha a transcrição de todos os trechos antes de dublar.")
    if provider == "nllb":
        return [row["text"] for row in service.translate_segments(segments, source_language, target_language)]
    if provider != "gemini":
        raise ValueError("Escolha um modelo de tradução disponível.")
    if source_language not in LANGUAGES or target_language not in LANGUAGES or source_language == target_language:
        raise ValueError("Escolha idiomas de origem e destino diferentes.")
    if service.read().get("offline"):
        raise ValueError("O modo offline está ativo. Desative-o para traduzir com Gemini.")
    key = gemini_key.strip() or service.review_api_key("gemini")
    if not key:
        raise ValueError("Informe a chave da API do provedor escolhido.")
    if timing_source is None:
        return translate_gemini_dialogue(segments, source_language, target_language, key)
    if any(
        row["start"] is None
        or row["end"] is None
        or not 0 <= row["start"] < row["end"]
        or not math.isfinite(row["end"])
        for row in segments
    ):
        raise ValueError("Confira o início e o fim de cada fala para adaptar a tradução ao áudio original.")
    source = service.managed_upload(timing_source)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("Instale o FFmpeg para extrair o áudio original.")
    with tempfile.TemporaryDirectory(prefix="traducao-") as directory:
        audio = Path(directory) / "original.mp3"
        _convert(
            ffmpeg,
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,webm",
            "-i",
            source,
            "-map",
            "0:a:0",
            "-af",
            "aresample=async=1:first_pts=0",
            "-vn",
            "-ac",
            1,
            "-ar",
            16000,
            "-c:a",
            "libmp3lame",
            "-b:a",
            "48k",
            audio,
        )
        if audio.stat().st_size > GEMINI_AUDIO_LIMIT:
            raise ValueError("O áudio excede o limite do Gemini. Use um vídeo mais curto ou traduza apenas o texto.")
        return translate_gemini_dialogue(
            segments, source_language, target_language, key, original_audio=audio.read_bytes()
        )


def dub_video(service, source, segments, dialogue, target_language, model_id, *, treat_audio=True):
    source = service.managed_upload(source)
    if model_id in qwen3_tts.MODEL_IDS:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise ValueError("Instale o FFmpeg para dublar vídeos.")
        if not qwen3_tts.installed(service.home):
            raise ValueError("Instale o ambiente isolado do Qwen3-TTS nesta tela antes de usá-lo.")
        python = qwen3_tts.qwen_python(service.home)
    else:
        ffmpeg, python = _tools(service)
    if any(segment["speaker"] < 1 for segment in segments):
        raise ValueError("Informe um número de personagem maior que zero.")
    if model_id not in service.model_choices():
        raise ValueError("Selecione um modelo de dublagem existente.")
    if model_id == "original" and target_language not in {"en", "zh"}:
        raise ValueError("O F5-TTS original é para inglês e chinês. Escolha outro modelo para este idioma.")
    if not segments or len(segments) != len(dialogue) or any(not text.strip() for text in dialogue):
        raise ValueError("Preencha a tradução de todos os trechos antes de dublar.")
    duration = video_duration(source)
    translated = [
        {**segment, "text": text.strip(), "end": min(segment["end"], duration)}
        for segment, text in zip(segments, dialogue, strict=True)
        if min(segment["end"], duration) - segment["start"] >= 1 / DUB_SAMPLE_RATE
    ]
    if not translated:
        raise ValueError("Revise os tempos do roteiro antes de gerar a dublagem.")

    data = service.read()
    identifier = uuid4().hex
    output = service.outputs / f"{identifier}-dublado.mp4"
    with tempfile.TemporaryDirectory(prefix="dublagem-", dir=service.outputs) as temporary:
        directory = Path(temporary)
        clips = [directory / f"{index}.wav" for index in range(len(translated))]
        references = speaker_references(segments)
        if not service._operation.acquire(blocking=False):
            raise ValueError("Aguarde a operação em execução.")
        try:
            if model_id == chatterbox.MODEL_ID:
                service._release_speech_model(keep_chatterbox=True)
                cast = {speaker: [] for speaker in references}
                for segment, clip in zip(translated, clips, strict=True):
                    cast[segment["speaker"]].append((segment["text"], clip))
                chatterbox.synthesize_cast(
                    python,
                    [(segment["reference"], cast[speaker]) for speaker, segment in references.items()],
                    target_language,
                    data["settings"]["device"],
                    offline=bool(data.get("offline")),
                )
            elif model_id in qwen3_tts.MODEL_IDS:
                service._release_speech_model(keep_qwen=True)
                cast = {speaker: [] for speaker in references}
                for segment, clip in zip(translated, clips, strict=True):
                    cast[segment["speaker"]].append((segment["text"], clip))
                qwen3_tts.synthesize_cast(
                    python,
                    [
                        (segment["reference"], segment.get("reference_transcript", segment["text"]), cast[speaker])
                        for speaker, segment in references.items()
                    ],
                    target_language,
                    data["settings"]["device"],
                    model_id=model_id,
                    x_vector_only=True,
                    offline=bool(data.get("offline")),
                )
            else:
                clips = []
                for index, segment in enumerate(translated):
                    reference = references[segment["speaker"]]
                    transcript = reference["text"] if reference["end"] - reference["start"] <= 12 else ""
                    entry = service.generate(
                        segment["text"],
                        str(reference["reference"]),
                        transcript,
                        model_id=model_id,
                        language=target_language,
                        _part_directory=directory,
                        _part_progress=(index, len(translated)),
                    )
                    clips.append(Path(entry["path"]))
        finally:
            if model_id not in (chatterbox.MODEL_ID, *qwen3_tts.MODEL_IDS) and service.generation_status()["running"]:
                service.set_generation_status(False, 100, "Geração concluída.")
            service._operation.release()
        track, aligned = _assemble_track(ffmpeg, translated, clips, directory, duration, treat_audio=treat_audio)
        audio_filter = "highpass=f=55,loudnorm=I=-17:TP=-1.5:LRA=7,apad" if treat_audio else "apad"
        result = directory / output.name
        _convert(
            ffmpeg,
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,webm",
            "-i",
            source,
            "-i",
            track,
            "-map",
            "0:V:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-af",
            audio_filter,
            "-ar",
            48000,
            "-shortest",
            "-movflags",
            "+faststart",
            result,
        )
        return (*_publish_video(result, output, aligned), aligned)


def _publish_video(result, output, segments):
    captions = output.with_suffix(".srt")
    staged_captions = result.with_suffix(".srt")
    staged_captions.write_text(subtitles(segments) if segments else "", encoding="utf-8")
    staged_captions.replace(captions)
    try:
        result.replace(output)
    except OSError:
        captions.unlink(missing_ok=True)
        raise
    return output, captions
