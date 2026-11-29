"""Speech activity detection and gap recovery windows for transcription."""

import math

import numpy as np


def speech_band(samples, rate):
    """Isolate the primary human vocal formant band (180–3800 Hz)."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.size < 64 or rate < 8000:
        return samples
    try:
        from scipy.signal import butter, sosfiltfilt

        nyquist = rate / 2.0
        low = min(0.45, 180.0 / nyquist)
        high = min(0.95, 3800.0 / nyquist)
        if not 0 < low < high < 1:
            return samples
        sos = butter(4, [low, high], btype="bandpass", output="sos")
        if samples.size <= 30:
            return samples
        return sosfiltfilt(sos, samples).astype(np.float32, copy=False)
    except Exception:
        return samples


def _split_long_window(samples, rate, start, end, max_window):
    """Split a long speech span at low-energy pauses so chunks stay within Whisper's 30s context."""
    windows = []
    step = max(1, round(rate * 0.04))
    cursor = float(start)
    while end - cursor > max_window:
        search_start = cursor + max_window * 0.55
        search_end = min(end, cursor + max_window)
        first = min(len(samples), max(0, round(search_start * rate)))
        last = min(len(samples), max(first, round(search_end * rate)))
        chunk = samples[first:last]
        frame_count = len(chunk) // step
        if frame_count >= 2:
            rms = np.sqrt(np.mean(np.square(chunk[: frame_count * step].reshape(-1, step)), axis=1))
            cut_index = int(np.argmin(rms))
            cut = search_start + (cut_index + 0.5) * step / rate
        else:
            cut = cursor + max_window
        cut = max(cursor + 1.0, min(end, cut))
        windows.append((float(cursor), float(cut)))
        cursor = cut
    if end - cursor >= 0.20:
        windows.append((float(cursor), float(end)))
    return windows


def _silero_speech_segments(samples, rate):
    """Use Silero VAD when available in the active Python environment."""
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except Exception:
        return None
    try:
        model = load_silero_vad()
        tensor = torch.from_numpy(np.asarray(samples, dtype=np.float32))
        timestamps = get_speech_timestamps(tensor, model, sampling_rate=rate, return_seconds=True)
        return [(float(item["start"]), float(item["end"])) for item in timestamps if item["end"] > item["start"]]
    except Exception:
        return None


def speech_segments(samples, rate, *, max_window=24.0, min_silence=0.45, pad_before=0.18, pad_after=0.22):
    """Return bounded speech-only windows (<= max_window seconds) for long-form ASR."""
    samples = np.asarray(samples, dtype=np.float32)
    duration = len(samples) / rate
    if duration <= 0.1:
        return []
    vocal = speech_band(samples, rate)
    raw = _silero_speech_segments(samples, rate)
    if raw is None:
        step = max(1, round(rate * 0.04))
        frame_count = len(samples) // step
        if frame_count < 2:
            return [(0.0, float(duration))]
        total_frames = samples[: frame_count * step].reshape(-1, step)
        vocal_frames = vocal[: frame_count * step].reshape(-1, step)
        total_rms = np.sqrt(np.mean(np.square(total_frames), axis=1))
        vocal_rms = np.sqrt(np.mean(np.square(vocal_frames), axis=1))
        peak = float(vocal_rms.max(initial=0.0))
        if peak < 0.0012:
            return []
        floor = float(np.percentile(vocal_rms, 20))
        threshold = max(0.0015, floor * 1.6, peak * 0.055)
        vocal_ratio = vocal_rms / np.maximum(total_rms, 1e-6)
        active = np.flatnonzero((vocal_rms >= threshold) & (vocal_ratio >= 0.22))
        if len(active) < 2:
            return []
        max_gap_frames = max(1, round(min_silence * rate / step))
        groups = np.split(active, np.flatnonzero(np.diff(active) > max_gap_frames) + 1)
        raw = []
        for group in groups:
            if len(group) < 2:
                continue
            begin = max(0.0, group[0] * step / rate - pad_before)
            finish = min(duration, (group[-1] + 1) * step / rate + pad_after)
            if finish - begin >= 0.25:
                raw.append((float(begin), float(finish)))
    if not raw:
        return []
    merged = []
    for begin, finish in sorted(raw):
        begin = max(0.0, begin)
        finish = min(duration, finish)
        if finish <= begin:
            continue
        if merged and begin - merged[-1][1] <= min_silence and finish - merged[-1][0] <= max_window:
            merged[-1] = (merged[-1][0], max(merged[-1][1], finish))
        else:
            merged.append((begin, finish))
    result = []
    for begin, finish in merged:
        result.extend(_split_long_window(vocal, rate, begin, finish, max_window))
    return result


def turns_to_speech_windows(turns, duration, *, max_window=24.0, merge_gap=1.0, pad=0.22):
    """Merge diarization speaker turns into bounded speech windows for Whisper."""
    cleaned = []
    for turn in sorted(turns, key=lambda row: (row["start"], row["end"])):
        start = max(0.0, float(turn["start"]) - pad)
        end = min(float(duration), float(turn["end"]) + pad)
        if math.isfinite(start) and math.isfinite(end) and end - start >= 0.15:
            cleaned.append((start, end))
    if not cleaned:
        return []
    merged = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + merge_gap and max(prev_end, end) - prev_start <= max_window:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    windows = []
    for start, end in merged:
        cursor = start
        while end - cursor > max_window:
            windows.append((float(cursor), float(cursor + max_window)))
            cursor += max_window
        if end - cursor >= 0.15:
            windows.append((float(cursor), float(end)))
    return windows


def _uncovered_spans(duration, segments, min_gap=0.55):
    uncovered = []
    cursor = 0.0
    for row in sorted(segments, key=lambda item: item["start"]):
        if row["start"] - cursor >= min_gap:
            uncovered.append((cursor, row["start"]))
        cursor = max(cursor, row["end"])
    if duration - cursor >= min_gap:
        uncovered.append((cursor, duration))
    return uncovered


def recovery_windows(samples, rate, segments, *, speaker_turns=None):
    """Find active human-speech intervals missing from an initial transcript."""
    samples = np.asarray(samples, dtype=np.float32)
    duration = len(samples) / rate
    uncovered = _uncovered_spans(duration, segments, min_gap=0.55)
    if not uncovered:
        return []

    if speaker_turns:
        # When neural diarization turns exist, only recover gaps where a speaker was actually detected.
        windows = []
        for gap_start, gap_end in uncovered:
            hits = []
            for turn in speaker_turns:
                shared_start = max(gap_start, float(turn["start"]))
                shared_end = min(gap_end, float(turn["end"]))
                if shared_end - shared_start >= 0.25:
                    begin = max(gap_start, shared_start - 0.15)
                    finish = min(gap_end, shared_end + 0.18)
                    hits.append((begin, finish))
            if not hits:
                continue
            hits.sort()
            merged = [hits[0]]
            for begin, finish in hits[1:]:
                if begin <= merged[-1][1] + 0.45 and finish - merged[-1][0] <= 18.0:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], finish))
                else:
                    merged.append((begin, finish))
            for begin, finish in merged:
                cursor = begin
                while finish - cursor > 18.0:
                    windows.append((float(cursor), float(cursor + 18.0)))
                    cursor += 18.0
                if finish - cursor >= 0.25:
                    windows.append((float(cursor), float(finish)))
        return windows

    vocal = speech_band(samples, rate)
    step = max(1, round(rate * 0.08))
    windows = []
    for start, end in uncovered:
        first, last = round(start * rate), round(end * rate)
        frames = samples[first:last]
        vocal_frames = vocal[first:last]
        frame_count = len(frames) // step
        if frame_count < 2:
            continue
        total_levels = np.sqrt(np.mean(np.square(frames[: frame_count * step].reshape(-1, step)), axis=1))
        levels = np.sqrt(np.mean(np.square(vocal_frames[: frame_count * step].reshape(-1, step)), axis=1))
        peak = float(levels.max())
        if peak < 0.0015 or peak < float(np.median(levels)) * 1.2:
            continue
        vocal_ratio = levels / np.maximum(total_levels, 1e-6)
        active = np.flatnonzero((levels >= max(0.001, peak * 0.075)) & (vocal_ratio >= 0.25))
        if len(active) < 2:
            continue
        groups = np.split(active, np.flatnonzero(np.diff(active) > 7) + 1)
        for group in groups:
            if len(group) < 2:
                continue
            begin = max(start, start + group[0] * step / rate - 0.16)
            finish = min(end, start + (group[-1] + 1) * step / rate + 0.20)
            while finish - begin > 18:
                windows.append((float(begin), float(begin + 18)))
                begin += 18
            if finish - begin >= 0.25:
                windows.append((float(begin), float(finish)))
    return windows


def _is_short_hallucination(row):
    from f5_tts.studio.dubbing_transcript import anomalous_duration, normalized_words, repeated_text

    text = (row.get("text") or "").strip()
    words = normalized_words(text)
    if not words:
        return True
    if repeated_text(text):
        return True
    # Catch 2-word stutters commonly hallucinated over noise (e.g. "Thank Thank").
    if len(words) == 2 and words[0] == words[1] and len(words[0]) >= 3:
        return True
    if anomalous_duration(row):
        return True
    return False


def merge_recovered(segments, recovered, windows):
    ordered = sorted(recovered, key=lambda row: row["start"])
    result = list(segments)
    window_index = 0
    for row in ordered:
        while window_index < len(windows) and windows[window_index][1] <= row["start"]:
            window_index += 1
        if window_index >= len(windows):
            break
        start, end = windows[window_index]
        if start - 0.12 <= row["start"] < end and start < row["end"] <= end + 0.12:
            first, last = max(start, row["start"]), min(end, row["end"])
            candidate = {**row, "start": first, "end": last, "recovered": True}
            if last - first >= 0.12 and not _is_short_hallucination(candidate):
                result.append(candidate)
    return sorted(result, key=lambda row: row["start"])
