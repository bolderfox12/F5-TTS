"""Worker for the isolated NVIDIA NeMo Sortformer Python environment."""

import json
import re
import sys
import traceback


def emit(progress, message):
    print(json.dumps({"progress": progress, "message": message}), flush=True)


def main():
    request = json.load(sys.stdin)
    try:
        import torch
        from nemo.collections.asr.models import SortformerEncLabelModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        emit(0.08, f"Carregando NVIDIA Sortformer em {device.upper()}…")
        model = SortformerEncLabelModel.from_pretrained(
            "nvidia/diar_streaming_sortformer_4spk-v2.1", map_location=device
        )
        model.eval()
        # Keep the model's own speaker-cache size and validation defaults intact.
        if device == "cuda":
            model.sortformer_modules.chunk_len = 340
            model.sortformer_modules.chunk_right_context = 40
            model.sortformer_modules.fifo_len = 40
            model.sortformer_modules.spkcache_update_period = 300
        emit(0.25, "Analisando turnos e possíveis falas sobrepostas…")
        predicted = model.diarize(audio=[request["audio"]], batch_size=1)
        rows = predicted[0] if predicted and isinstance(predicted[0], list) else predicted
        turns = []
        for row in rows:
            if isinstance(row, dict):
                start = row.get("start", row.get("begin", row.get("start_time", row.get("begin_seconds"))))
                end = row.get("end", row.get("end_time", row.get("end_seconds")))
                speaker = row.get("speaker", row.get("speaker_id", row.get("speaker_label")))
            elif isinstance(row, str):
                # NeMo's public diarize() API returns rows like "0.00 1.28 speaker_0".
                values = row.replace(",", " ").split()
                if len(values) < 3:
                    continue
                start, end, speaker = values[:3]
            else:
                values = list(row)
                if len(values) < 3:
                    continue
                start, end, speaker = values[:3]
            if start is None or end is None or speaker is None:
                continue
            try:
                start, end = float(start), float(end)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Formato de turno NVIDIA inesperado: {row!r}") from error
            speaker = str(speaker)
            if speaker.lower().startswith("speaker_"):
                speaker = speaker.split("_", 1)[1]
            if end > start:
                turns.append({"start": start, "end": end, "speaker": speaker})
        if not turns:
            raise ValueError(
                "Sortformer não detectou falas nesse áudio. Tente separar a voz do fundo ou usar o método atual."
            )
        emit(0.98, "Diarização NVIDIA concluída.")
        print(json.dumps({"turns": turns}, ensure_ascii=False), flush=True)
    except Exception as error:
        trace = traceback.format_exc()
        frames = re.findall(r'File "([^"\n]+)", line (\d+), in ([^\n]+)', trace)
        location = " → ".join(f"{path.rsplit('/', 1)[-1]}:{line} {function}" for path, line, function in frames[-3:])
        detail = f"{error} · etapa interna: {location}" if location else str(error)
        print(json.dumps({"error": detail, "traceback": trace}, ensure_ascii=False), flush=True)
        raise


if __name__ == "__main__":
    main()
