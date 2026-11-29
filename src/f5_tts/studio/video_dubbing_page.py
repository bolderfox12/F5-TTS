"""Review the cast and transcript before generating a dubbed video."""

import json
import re
import threading
from collections import Counter, deque
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import UUID, uuid4

from nicegui import app, ui

from f5_tts.studio import (
    chatterbox_backend as chatterbox,
)
from f5_tts.studio import (
    gemini_tts,
    google_cloud_tts,
)
from f5_tts.studio import (
    qwen3_tts_backend as qwen3_tts,
)
from f5_tts.studio.adr_panel import take_panel
from f5_tts.studio.adr_recorder import ADRRecorder
from f5_tts.studio.audio_cleanup import audio_cleanup_handoff_url
from f5_tts.studio.demucs_backend import demucs_command
from f5_tts.studio.dubbing_activity import observe_requests
from f5_tts.studio.dubbing_review import (
    GEMINI_VOICE_MODELS,
    DubbingProject,
    ExportRequest,
    ReviewLine,
    VoiceRequest,
)
from f5_tts.studio.dubbing_review_api import register_dubbing_routes
from f5_tts.studio.dubbing_review_panel import speech_card
from f5_tts.studio.dubbing_transcript import needs_translation_review, same_timed_line, transcript_warnings
from f5_tts.studio.local_tools import KOTOBA_WHISPER_JA, srt_time
from f5_tts.studio.montage_page import send_to_video_editor
from f5_tts.studio.music_library import delete_music, list_music
from f5_tts.studio.script_review import (
    ask_about_dubbing_line,
    shorten_dubbing_line,
    translate_dubbing_line,
)
from f5_tts.studio.sortformer_diarization import install as install_sortformer
from f5_tts.studio.sortformer_diarization import installed as sortformer_installed
from f5_tts.studio.video_dubbing import (
    GEMINI_TRANSCRIPTION,
    VIDEO_EXTENSIONS,
    VIDEO_LIMIT,
    analyze_subtitle_file,
    analyze_video,
    check_vocal_profiles,
    reanalyze_speakers_sortformer,
    speaker_references,
    translate_dialogue,
)
from f5_tts.studio.video_editor_panel import caption_track, original_player, video_editor
from f5_tts.studio.video_probe import video_duration
from f5_tts.studio.video_timeline import VideoTimeline
from f5_tts.studio.vocal_profiles import PROFILE_LABELS, profile_check_status


LANGUAGES = {
    "pt": "Português",
    "en": "English",
    "es": "Español",
    "fr": "Français",
    "de": "Deutsch",
    "ko": "Coreano · 한국어",
    "ja": "Japonês · 日本語",
    "zh": "Chinês (mandarim) · 中文",
}
ACTIVITIES = {
    "analyze_video": "Transcrição e separação de vozes",
    "analyze_subtitle_file": "Importação de legenda para dublagem",
    "reanalyze_speakers_sortformer": "Identificação de personagens NVIDIA",
    "check_vocal_profiles": "Checagem de perfis vocais",
    "translate_dialogue": "Tradução do roteiro",
    "translate_dubbing_line": "Tradução de fala isolada",
    "ask_about_dubbing_line": "Assistente de tradução por fala",
    "shorten_dubbing_line": "Ajuste de duração da fala",
    "fit_preview": "Sincronização das falas",
    "regenerate": "Síntese da fala",
    "prepare": "Preparação das falas",
    "export": "Renderização da dublagem",
    "guide": "Separação do áudio de fundo",
    "test_connection": "Teste do Google Cloud",
    "import_credentials": "Importação de credencial do Google Cloud",
    "choose_take": "Seleção de take",
    "forget_take": "Remoção de take",
    "remove_line": "Remoção de fala suspeita",
    "install": "Instalação de dependências isoladas",
}


def _safe_error_detail(error):
    detail = str(error)
    detail = re.sub(r"AIza[0-9A-Za-z_-]{30,}", "[chave removida]", detail)
    detail = re.sub(r"\bhf_[A-Za-z0-9]{20,}\b", "[token removido]", detail)
    detail = re.sub(r"\b(?:sk|rk)-[A-Za-z0-9_-]{20,}\b", "[chave removida]", detail)
    detail = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~-]+", r"\1[token removido]", detail)
    detail = re.sub(r"(?i)([?&](?:key|token|access_token)=)[^&\s]+", r"\1[removido]", detail)
    return detail[:500]


def register_video_dubbing_page(service, shell, studio_action):
    t = service.translate_ui
    projects = {}
    draft_path = service.home / "dubbing-draft.json"
    active_page = None
    register_dubbing_routes(app, projects)

    @ui.page("/video-dubbing")
    def ai_page():
        video_dubbing_page(False)

    @ui.page("/video-dubbing-human")
    def human_page():
        video_dubbing_page(True)

    def video_dubbing_page(initial_human):
        nonlocal active_page
        page = object()
        active_page = page
        human = initial_human
        take_offsets = {}
        source = None
        subtitle_state = {"path": None, "name": ""}
        analysis_mode = {"subtitles": False}
        segments = []
        dubbing_range = None
        analyzed_language = None
        busy = False
        operation_cancel = threading.Event()
        cancel_button = None
        cancel_button_panel = None
        translation_key = None
        dialogue = []
        original_timeline = None
        project = None
        previews = {}
        cloud_cards = {}
        last_cloud_revision = None
        gemini_cast = {}
        shorter_lines = {}
        original = None
        source_name = ""
        profile_filter = "all"
        selected_lines = set()
        line_chats = {}
        last_saved = None
        activity_events = deque(maxlen=1000)
        activity_totals = Counter()
        last_progress_log = None
        activity_panel_open = {"value": False}

        def record_activity(message, **totals):
            activity_events.append((datetime.now().strftime("%H:%M:%S"), message, totals))

        def refresh_activity():
            refresh_cloud_cards()
            if not activity_events:
                return
            while activity_events:
                stamp, message, totals = activity_events.popleft()
                activity_totals.update(totals)
                with activity_log:
                    ui.label(f"[{stamp}] {message}").style(
                        "color: #ccfbf1 !important; white-space: pre-wrap; overflow-wrap: anywhere;"
                    ).classes("w-full font-mono text-sm")
                activity_scroll.scroll_to(percent=1.0)
            activity_summary.set_text(
                t(
                    "Nesta aba: {value_0} chamadas de API, {value_1} falhas, {value_2} tokens informados, "
                    "{value_3} caracteres enviados à síntese.",
                    value_0=activity_totals["calls"],
                    value_1=activity_totals["failed"],
                    value_2=activity_totals["tokens"],
                    value_3=activity_totals["characters"],
                )
            )

        def clear_activity():
            activity_events.clear()
            activity_totals.clear()
            activity_log.clear()
            record_activity(t("Console limpo."))
            refresh_activity()

        async def action(fn, *args, **kwargs):
            label = ACTIVITIES.get(getattr(fn, "__name__", ""))

            def run_operation():
                started = perf_counter()
                if label:
                    record_activity(t(label) + " · " + t("Iniciada"))
                with observe_requests(record_activity):
                    try:
                        output = fn(*args, **kwargs)
                    except chatterbox.SynthesisCancelled:
                        record_activity((t(label) + " · Cancelada") if label else t("Processo cancelado pelo usuário."))
                        return None
                    except Exception as error:
                        if label:
                            record_activity(
                                f"{t(label)} · {t('Falhou')} ({type(error).__name__}): {_safe_error_detail(error)}"
                            )
                        raise
                if label:
                    record_activity(f"{t(label)} · {t('Concluída')} · {perf_counter() - started:.2f} s")
                return output

            try:
                return await studio_action(run_operation)
            finally:
                refresh_activity()

        def save_draft(*, manual=False):
            nonlocal last_saved
            if active_page is not page:
                if manual:
                    ui.notify(t("Atualize esta aba para abrir o rascunho mais recente."), type="warning")
                return
            if source is None or busy:
                return
            state = {
                "source": str(source),
                "source_name": source_name,
                "subtitle_path": str(subtitle_state["path"]) if subtitle_state.get("path") else None,
                "subtitle_name": subtitle_state.get("name", ""),
                "dubbing_range": list(dubbing_range) if dubbing_range else None,
                "rows": [
                    {**row, "reference": str(row["reference"])} if row.get("reference") else dict(row)
                    for row in segments
                ],
                "dialogue": list(dialogue),
                "analyzed_language": analyzed_language,
                "project": project.draft_state() if project else None,
                "take_offsets": {str(identifier): offset for identifier, offset in take_offsets.items()},
                "gemini_cast": {str(speaker): voice for speaker, voice in gemini_cast.items()},
                "line_chats": line_chats,
                "settings": {name: control.value for name, control in draft_settings.items()},
            }
            if state != last_saved:
                try:
                    service._write_json(draft_path, state)
                except OSError:
                    draft_status.set_text(t("Não foi possível salvar o rascunho."))
                    return
                last_saved = state
            draft_status.set_text(t("Rascunho salvo neste Studio."))
            if manual:
                ui.notify(t("Rascunho salvo neste Studio."), type="positive")

        def new_dubbing():
            nonlocal active_page
            if active_page is not page or busy:
                return
            try:
                draft_path.unlink(missing_ok=True)
            except OSError:
                ui.notify(t("Não foi possível excluir o rascunho."), type="negative")
                return
            if project:
                projects.pop(project.id, None)
            active_page = None
            ui.navigate.to("/video-dubbing-human" if human else "/video-dubbing")

        def show_original():
            nonlocal original, original_timeline
            source_preview.clear()
            with source_preview:
                ui.label(t("Vídeo original")).classes("text-lg font-semibold")
                original = original_player(service, action, source)
                original_timeline = VideoTimeline(
                    t, original, select_range=True, on_range=update_dubbing_range
                ).classes("w-full")
                original_timeline.set_range(dubbing_range)
                if segments:
                    original_timeline.set_tracks(original=[caption_track(t("Transcrição original"), segments)])
                display_dubbing_range()
            recorder.set_video(original)
            upload_status.set_text(source_name)
            source_preview.set_visibility(True)
            uploader.disable()
            save_button.enable()
            new_button.enable()

        def display_dubbing_range():
            if dubbing_range:
                start, end = dubbing_range
                range_status.set_text(
                    t("Dublagem entre {value_0} e {value_1}", value_0=srt_time(start), value_1=srt_time(end))
                )
            else:
                range_status.set_text(t("Dublagem do vídeo inteiro"))

        def update_dubbing_range(event):
            nonlocal dubbing_range
            values = event.args
            try:
                start, end = float(values["start"]), float(values["end"])
                duration = float(values["duration"])
            except (KeyError, TypeError, ValueError):
                return
            if not 0 <= start < end <= duration:
                return
            dubbing_range = (start, end)
            if original_timeline:
                original_timeline.set_range(dubbing_range)
            display_dubbing_range()
            record_activity(
                t("Trecho para dublar: {value_0} – {value_1}", value_0=srt_time(start), value_1=srt_time(end))
            )
            save_draft()

        def dub_full_video():
            nonlocal dubbing_range
            dubbing_range = None
            if original_timeline:
                original_timeline.set_range(None)
            display_dubbing_range()
            record_activity(t("Dublagem do vídeo inteiro"))
            save_draft()

        def clear_result():
            result.clear()
            render_status.set_text("")
            source_preview.set_visibility(source is not None)

        progress_state = (0, "", {})
        progress_running = False

        def update_progress(value, message, **values):
            nonlocal progress_state, last_progress_log
            progress_state = value, message, values
            text = t(message, **values)
            bucket = int(value * 20)
            if (bucket, text) != last_progress_log:
                last_progress_log = (bucket, text)
                record_activity(f"{round(value * 100)}% · {text}")

        def redraw_progress():
            value, message, values = progress_state
            text = t(message, **values)
            console_progress_bar.set_value(value)
            if progress_running and not value:
                console_progress_bar.props("indeterminate")
            else:
                console_progress_bar.props(remove="indeterminate")
            console_progress_label.set_text(f"{round(value * 100)}% · {text}")

        def set_activity_panel_open(value):
            activity_panel_open["value"] = value
            activity_panel.set_visibility(value)
            console_toggle.set_text(t("Recolher console") if value else t("Console de atividades"))
            ui.run_javascript(
                f"""(() => {{
                    const card = getHtmlElement('{activity_card.id}');
                    if (!card) return;
                    const key = 'f5-studio-dubbing-console-position';
                    let saved = null;
                    try {{ saved = JSON.parse(localStorage.getItem(key) || 'null'); }} catch (_) {{}}
                    if ({str(value).lower()}) {{
                        card.dataset.f5PanelOpen = '1';
                        card.style.minHeight = '12rem';
                        card.style.height = Number.isFinite(saved?.height)
                            ? Math.max(192, saved.height) + 'px'
                            : 'min(28rem, calc(100vh - 1rem))';
                    }} else {{
                        if (card.dataset.f5PanelOpen === '1') {{
                            const size = card.getBoundingClientRect();
                            const rect = getHtmlElement('{activity_sticky.id}').getBoundingClientRect();
                            localStorage.setItem(key, JSON.stringify({{left:rect.left, top:rect.top,
                                width:size.width, height:size.height}}));
                        }}
                        card.dataset.f5PanelOpen = '0';
                        card.style.minHeight = '0';
                        card.style.height = 'auto';
                    }}
                }})()"""
            )

        def toggle_activity_panel():
            set_activity_panel_open(not activity_panel_open["value"])

        def begin_progress(message):
            nonlocal last_progress_log, progress_running
            last_progress_log = None
            progress_running = True
            set_activity_panel_open(True)
            update_progress(0, message)
            redraw_progress()
            progress_timer.activate()

        def end_progress():
            nonlocal progress_running
            progress_running = False
            redraw_progress()
            progress_timer.deactivate()

        def switch_mode(value):
            nonlocal human
            if busy:
                return
            if value != human:
                path = "/video-dubbing-human" if value else "/video-dubbing"
                ui.run_javascript(f"history.replaceState(null, '', '{path}')")
                if not value:
                    recorder.run_method("closeMic")
            human = value
            heading.set_text(t("Dublagem convencional com humanos" if human else "Dublagem por IA"))
            ai_settings.set_visibility(not human)
            line_ai_provider.set_visibility(not human)
            adr_controls.set_visibility(human)
            auto_speed.set_visibility(not human)
            treat_human.set_visibility(human)
            latency_group.set_visibility(human)
            mode_buttons[0].props(
                "unelevated" if not human else "outline", remove="outline" if not human else "unelevated"
            )
            mode_buttons[1].props("unelevated" if human else "outline", remove="outline" if human else "unelevated")
            review.refresh()

        def restore_draft():
            nonlocal source, source_name, project, analyzed_language, last_saved, dubbing_range
            try:
                state = json.loads(draft_path.read_text(encoding="utf-8"))
                video = service.managed_upload(state["source"])
                rows = state["rows"]
                restored = (
                    DubbingProject.restore_draft(service, video, rows, state["project"]) if state["project"] else None
                )
            except FileNotFoundError:
                return
            except (OSError, KeyError, TypeError, ValueError):
                draft_status.set_text(t("Não foi possível reabrir o rascunho."))
                new_button.enable()
                return
            for name, control in draft_settings.items():
                if name in state["settings"]:
                    value = state["settings"][name]
                    if not hasattr(control, "options") or value in control.options:
                        control.set_value(value)
            source, source_name, project = video, state["source_name"], restored
            subtitle_path = state.get("subtitle_path")
            if subtitle_path:
                candidate = Path(subtitle_path).resolve()
                if candidate.is_relative_to(service.uploads.resolve()) and candidate.is_file():
                    try:
                        from f5_tts.studio.video_dubbing import parse_subtitle_file

                        parse_subtitle_file(candidate)
                    except (OSError, ValueError):
                        pass
                    else:
                        subtitle_state.update(path=candidate, name=state.get("subtitle_name", candidate.name))
                        subtitle_status.set_text(t("Legenda carregada: {value_0}", value_0=subtitle_state["name"]))
                        analysis_hint.set_text(
                            t(
                                "Legenda carregada: “Usar legenda e separar vozes” usa o SRT/VTT; “Transcrever e separar vozes” ignora a legenda e transcreve o áudio."
                            )
                        )
                        subtitle_button.set_enabled(True)
            saved_range = state.get("dubbing_range")
            dubbing_range = tuple(map(float, saved_range)) if saved_range else None
            analyzed_language = state["analyzed_language"]
            segments.extend(rows)
            dialogue.extend(state["dialogue"])
            take_offsets.update({UUID(identifier): value for identifier, value in state["take_offsets"].items()})
            gemini_cast.update({int(speaker): voice for speaker, voice in state.get("gemini_cast", {}).items()})
            if isinstance(state.get("line_chats"), dict):
                line_chats.update(
                    {
                        key: [
                            row
                            for row in rows[-8:]
                            if isinstance(row, dict)
                            and row.get("role") in ("user", "assistant")
                            and isinstance(row.get("text"), str)
                        ]
                        for key, rows in state["line_chats"].items()
                        if isinstance(rows, list)
                    }
                )
            if project:
                projects[project.id] = project
            last_saved = state
            show_original()
            set_busy(False)

        with shell(
            "Dublagem convencional com humanos" if human else "Dublagem por IA",
            local_navigation={
                "/video-dubbing": lambda: switch_mode(False),
                "/video-dubbing-human": lambda: switch_mode(True),
            },
        ):
            heading = ui.label(t("Dublagem convencional com humanos" if human else "Dublagem por IA")).classes(
                "studio-title"
            )
            with ui.row().classes("w-full"):
                mode_buttons = [
                    ui.button(t("Dublagem por IA"), on_click=lambda: switch_mode(False)).props("no-caps"),
                    ui.button(t("Dublagem convencional com humanos"), on_click=lambda: switch_mode(True)).props(
                        "no-caps"
                    ),
                ]

            ui.label(t("Separe as vozes do vídeo, revise a transcrição e duble no idioma escolhido.")).classes(
                "studio-muted"
            )
            with ui.row().classes("w-full items-center"):
                save_button = ui.button(
                    t("Salvar dublagem"), icon="save", on_click=lambda: save_draft(manual=True)
                ).props("outline no-caps")
                new_button = ui.button(t("Nova dublagem"), icon="add", on_click=lambda: discard_dialog.open()).props(
                    "flat no-caps"
                )
                draft_status = ui.label().classes("studio-muted")
            save_button.disable()
            new_button.disable()
            with ui.dialog() as discard_dialog, ui.card():
                ui.label(t("Excluir o rascunho atual e iniciar uma nova dublagem?"))
                with ui.row():
                    ui.button(t("Cancelar"), on_click=discard_dialog.close).props("flat no-caps")
                    ui.button(t("Excluir rascunho"), on_click=new_dubbing, color="negative").props("no-caps")
            with ui.card().classes("studio-card w-full"):
                ui.label(t("Vídeo e modelo de transcrição")).classes("text-lg font-semibold")
                upload_status = ui.label(t("Envie um vídeo MP4, MOV, MKV ou WebM de até 500 MB."))

                async def receive(event):
                    nonlocal source, busy, project, source_name, dubbing_range
                    if busy or source is not None or active_page is not page:
                        return
                    suffix = Path(event.file.name).suffix.lower()
                    if suffix not in VIDEO_EXTENSIONS or event.file.size() > VIDEO_LIMIT:
                        ui.notify(t("Envie um vídeo MP4, MOV, MKV ou WebM de até 500 MB."), type="warning")
                        uploader.reset()
                        return
                    path = service.uploads / (uuid4().hex + suffix)
                    busy = True
                    analyze.disable()
                    try:
                        await event.file.save(path)
                    except Exception as error:
                        path.unlink(missing_ok=True)
                        record_activity(f"{t('Falha ao receber o vídeo')} ({type(error).__name__})")
                        ui.notify(t(str(error)), type="negative")
                    else:
                        record_activity(t("Vídeo recebido e pronto para transcrição."))
                        source = path
                        source_name = event.file.name
                        origin.set_value("ja" if input_model.value == KOTOBA_WHISPER_JA else "auto")
                        dubbing_range = None
                        project = None
                        previews.clear()
                        shorter_lines.clear()
                        take_offsets.clear()
                        segments.clear()
                        dialogue.clear()
                        line_chats.clear()
                        update_speakers.set_value(False)
                        update_speakers.set_visibility(False)
                        review.refresh()
                        clear_result()
                        show_original()
                        status.set_text("")
                        mix.set_visibility(False)
                    finally:
                        busy = False
                        add_line_button.set_enabled(source is not None)
                        guide_button.set_enabled(source is not None)
                        analyze.set_enabled(source is not None)
                        subtitle_uploader.set_enabled(source is not None)
                        subtitle_button.set_enabled(source is not None and subtitle_state.get("path") is not None)
                        uploader.reset()
                        save_draft()

                uploader = (
                    ui.upload(
                        label=t("Escolher vídeo"),
                        auto_upload=True,
                        max_file_size=VIDEO_LIMIT,
                        on_upload=receive,
                        on_rejected=lambda: ui.notify(
                            t("Envie um vídeo MP4, MOV, MKV ou WebM de até 500 MB."), type="warning"
                        ),
                    )
                    .props(f'accept="{",".join(VIDEO_EXTENSIONS)}"')
                    .classes("w-full")
                )

                async def receive_subtitle(event):
                    if busy or active_page is not page:
                        return
                    suffix = Path(event.file.name).suffix.lower()
                    if suffix not in {".srt", ".vtt"} or event.file.size() > 15_000_000:
                        ui.notify(t("Envie uma legenda SRT ou VTT de até 15 MB."), type="warning")
                        subtitle_uploader.reset()
                        return
                    path = service.uploads / (uuid4().hex + suffix)
                    try:
                        await event.file.save(path)
                        from f5_tts.studio.video_dubbing import parse_subtitle_file

                        parse_subtitle_file(path)
                    except Exception as error:
                        path.unlink(missing_ok=True)
                        record_activity(f"{t('Falha ao importar legenda')} ({type(error).__name__})")
                        ui.notify(t(_safe_error_detail(error)), type="negative")
                        subtitle_uploader.reset()
                        return
                    old_path = subtitle_state.get("path")
                    if old_path:
                        Path(old_path).unlink(missing_ok=True)
                    subtitle_state.update(path=path, name=event.file.name)
                    subtitle_status.set_text(t("Legenda carregada: {value_0}", value_0=event.file.name))
                    subtitle_button.set_enabled(not busy and source is not None)
                    analysis_hint.set_text(
                        t(
                            "Legenda carregada: “Usar legenda e separar vozes” usa o SRT/VTT; “Transcrever e separar vozes” ignora a legenda e transcreve o áudio."
                        )
                    )
                    save_draft()
                    record_activity(t("Legenda carregada e validada."))

                with ui.column().classes("w-full gap-1"):
                    ui.label(t("Importar legenda para dublagem")).classes("text-lg font-semibold")
                    ui.label(t("Envie um arquivo SRT ou VTT. Você pode carregá-lo antes ou depois do vídeo.")).classes(
                        "studio-muted"
                    )
                    with ui.row().classes("w-full items-center"):
                        subtitle_uploader = (
                            ui.upload(
                                label=t("Enviar legenda SRT/VTT"),
                                auto_upload=True,
                                max_file_size=15_000_000,
                                max_files=1,
                                on_upload=receive_subtitle,
                            )
                            .props('accept=".srt,.vtt"')
                            .classes("w-full max-w-md")
                        )
                    subtitle_status = ui.label("").classes("studio-muted")

                with ui.row().classes("w-full"):
                    origin = ui.select(
                        {"auto": t("Detectar automaticamente pelo vídeo"), **LANGUAGES},
                        value="auto",
                        label=t("Idioma original"),
                    ).props("outlined")
                    input_model = ui.select(
                        {
                            "openai/whisper-small": t("Whisper Small · mais leve"),
                            "openai/whisper-large-v3-turbo": t("Whisper Turbo · mais pesado"),
                            KOTOBA_WHISPER_JA: t("Kotoba-Whisper v2 · japonês especializado"),
                            GEMINI_TRANSCRIPTION: t("Gemini · transcrição e personagens"),
                        },
                        value="openai/whisper-small",
                        label=t("Modelo de transcrição"),
                    ).props("outlined")

                    def adjust_language_for_asr(event):
                        japanese_model = event.value == KOTOBA_WHISPER_JA
                        if japanese_model:
                            origin.set_value("ja")
                        origin.set_enabled(not busy and not japanese_model)
                        japanese_model_note.set_visibility(japanese_model)

                    input_model.on_value_change(adjust_language_for_asr)
                    japanese_model_note = ui.label(
                        t("Kotoba-Whisper é especializado em japonês; o idioma de origem é definido automaticamente.")
                    ).classes("studio-muted")
                    japanese_model_note.set_visibility(False)
                ui.label(
                    t(
                        "Com Whisper ou Gemini, o idioma é detectado durante a transcrição. Você pode escolher outro idioma manualmente."
                    )
                ).classes("studio-muted")

                use_sortformer = ui.checkbox(
                    t("Identificar personagens com NVIDIA Sortformer (até 4 vozes)"),
                    value=sortformer_installed(service.home),
                )
                ui.label(
                    t(
                        "Usa diarização NVIDIA local para até 4 vozes. A instalação do NeMo e o primeiro download do modelo são grandes. Não exige aprovação dos modelos pyannote; pode usar um token Hugging Face de leitura para baixar o modelo. A identificação atual continua disponível como alternativa."
                    )
                ).classes("studio-muted")
                hf_token = (
                    ui.input(
                        t("Token Hugging Face (para baixar o modelo NVIDIA, se solicitado)"),
                        password=True,
                        password_toggle_button=True,
                    )
                    .props("outlined autocomplete=off")
                    .classes("w-full max-w-md")
                )
                hf_token.set_visibility(False)
                ui.link(
                    "Modelo NVIDIA Sortformer",
                    "https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1",
                    new_tab=True,
                )
                install_sortformer_button = ui.button(t("Instalar dependências NVIDIA NeMo"), icon="download")
                install_sortformer_button.set_visibility(False)

                def show_sortformer_options(event=None):
                    active = bool(use_sortformer.value)
                    hf_token.set_visibility(active)
                    install_sortformer_button.set_visibility(active and not sortformer_installed(service.home))

                use_sortformer.on_value_change(show_sortformer_options)
                show_sortformer_options()

                async def setup_sortformer():
                    if busy:
                        return
                    set_busy(True)
                    begin_progress("Preparando NVIDIA Sortformer em ambiente isolado…")
                    try:
                        result = await action(
                            install_sortformer,
                            service.home,
                            report=lambda message: update_progress(0, message),
                            cancel_event=operation_cancel,
                        )
                        if result:
                            ui.notify(t("NVIDIA Sortformer instalado no ambiente isolado."), type="positive")
                            install_sortformer_button.set_visibility(False)
                    finally:
                        end_progress()
                        set_busy(False)

                install_sortformer_button.on_click(setup_sortformer)

                ui.label(t("Ao transcrever com Gemini, o áudio extraído do vídeo é enviado ao Google.")).classes(
                    "studio-muted"
                ).bind_visibility_from(input_model, "value", lambda value: value == GEMINI_TRANSCRIPTION)
                with ui.column().classes("w-full") as gemini_options:
                    gemini_key = (
                        ui.input(
                            t("Chave Gemini (opcional se já configurada)"),
                            password=True,
                            password_toggle_button=True,
                        )
                        .props("outlined autocomplete=off")
                        .classes("w-full max-w-md")
                    )
                gemini_options.set_visibility(False)

                def set_busy(value):
                    nonlocal busy
                    busy = value
                    if value:
                        operation_cancel.clear()
                    if cancel_button is not None:
                        cancel_button.set_visibility(value)
                        cancel_button.set_enabled(value)
                    if cancel_button_panel is not None:
                        cancel_button_panel.set_visibility(value)
                        cancel_button_panel.set_enabled(value)
                    uploader.set_enabled(not value and source is None)
                    subtitle_uploader.set_enabled(not value)
                    subtitle_button.set_enabled(
                        not value and source is not None and subtitle_state.get("path") is not None
                    )
                    save_button.set_enabled(not value and source is not None)
                    new_button.set_enabled(not value and source is not None)
                    origin.set_enabled(not value and input_model.value != KOTOBA_WHISPER_JA)
                    input_model.set_enabled(not value)
                    use_sortformer.set_enabled(not value)
                    hf_token.set_enabled(not value)
                    install_sortformer_button.set_enabled(not value)
                    expected_voices.set_enabled(not value)
                    separate_vocals.set_enabled(not value)
                    recover_missing.set_enabled(not value)
                    update_speakers.set_enabled(not value)
                    update_speakers.set_visibility(bool(project and segments))
                    gemini_key.set_enabled(not value)
                    analyze.set_enabled(not value and source is not None)
                    destination.set_enabled(not value)
                    translation_provider.set_enabled(not value)
                    line_ai_provider.set_enabled(not value)
                    sync_translation.set_enabled(not value)
                    output_model.set_enabled(not value)
                    qwen_x_vector_only.set_enabled(not value)
                    install_qwen_button.set_enabled(not value)
                    add_line_button.set_enabled(not value and source is not None)
                    guide_button.set_enabled(not value and source is not None)
                    for button in mode_buttons:
                        button.set_enabled(not value)
                    treat_audio.set_enabled(not value)
                    mix.set_visibility(bool(project and segments))
                    for element in (
                        background,
                        voice_volume,
                        auto_speed,
                        auto_fit,
                        treat_human,
                        latency,
                        preview_button,
                        export_button,
                    ):
                        element.set_enabled(not value)
                    review.refresh()
                    if not value:
                        if operation_cancel.is_set():
                            status.set_text(t("Processo encerrado. Você pode continuar depois."))
                        save_draft()

                def cancel_operation():
                    if not busy:
                        return
                    operation_cancel.set()
                    if cancel_button is not None:
                        cancel_button.set_enabled(False)
                    if cancel_button_panel is not None:
                        cancel_button_panel.set_enabled(False)
                    record_activity(t("Cancelamento solicitado; encerrando o processo em andamento…"))
                    status.set_text(t("Cancelando o processo atual…"))

                async def transcribe(*, subtitle_path=None):
                    nonlocal analyzed_language, project
                    if busy or source is None:
                        return
                    if (
                        subtitle_path is None
                        and not rebuild_lines.value
                        and any(row["start"] is None or row["end"] is None for row in segments)
                    ):
                        return ui.notify(
                            t("Preencha os tempos das falas antes de atualizar a transcrição."), type="warning"
                        )
                    source_language = origin.value
                    if subtitle_path and source_language == "auto":
                        return ui.notify(
                            t(
                                "Para usar uma legenda, selecione manualmente o idioma original; a detecção automática é feita ao transcrever o áudio."
                            ),
                            type="warning",
                        )
                    count = expected_voices.value
                    if count is not None and (count < 1 or int(count) != count):
                        return ui.notify(
                            t("Informe um número inteiro de vozes ou deixe a quantidade em branco."), type="warning"
                        )
                    start_message = (
                        "Usando os tempos da legenda e analisando as vozes…"
                        if subtitle_path
                        else "Detectando o idioma e transcrevendo…"
                        if source_language == "auto"
                        else "Transcrevendo e identificando as vozes…"
                    )
                    status.set_text(t(start_message))
                    begin_progress(start_message)
                    set_busy(True)
                    try:
                        found = None
                        if (
                            project is not None
                            and subtitle_path is None
                            and update_speakers.value
                            and use_sortformer.value
                            and not rebuild_lines.value
                        ):
                            updates = await action(
                                reanalyze_speakers_sortformer,
                                service,
                                source,
                                segments,
                                source_language,
                                input_model.value,
                                speaker_count=int(count) if count is not None else None,
                                hf_token=hf_token.value,
                                separate_vocals=separate_vocals.value,
                                time_range=dubbing_range,
                                on_progress=update_progress,
                                cancel_event=operation_cancel,
                            )
                            if updates:
                                for update in updates:
                                    row = segments[update["index"]]
                                    row["overlap"] = update["overlap"]
                                    if update.get("manual"):
                                        continue
                                    if row.get("speaker") != update["speaker"]:
                                        row["speaker"] = update["speaker"]
                                        row.pop("preferred_reference", None)
                                        row.pop("reference", None)
                                        row.pop("reference_duration", None)
                                        project.attach_reference(list(project.rows)[update["index"]], row)
                                    if update["overlap"]:
                                        row.pop("preferred_reference", None)
                                previews.clear()
                                shorter_lines.clear()
                                clear_result()
                                save_draft()
                                review.refresh()
                                ui.notify(
                                    t(
                                        "Personagens atualizados. Texto, tradução, tempos e ajustes manuais foram preservados."
                                    ),
                                    type="positive",
                                )
                            if updates is not None:
                                update_progress(1, "Análise de personagens concluída.")
                            update_speakers.set_value(False)
                            return
                        if subtitle_path:
                            found = await action(
                                analyze_subtitle_file,
                                service,
                                source,
                                subtitle_path,
                                speaker_count=int(count) if count is not None else None,
                                separate_vocals=separate_vocals.value,
                                use_sortformer=use_sortformer.value,
                                hf_token=hf_token.value,
                                time_range=dubbing_range,
                                on_progress=update_progress,
                                cancel_event=operation_cancel,
                            )
                        else:
                            analysis_result = await action(
                                analyze_video,
                                service,
                                source,
                                source_language,
                                input_model.value,
                                gemini_key=gemini_key.value if input_model.value == GEMINI_TRANSCRIPTION else "",
                                on_progress=update_progress,
                                recover_missing=recover_missing.value,
                                speaker_count=int(count) if count is not None else None,
                                separate_vocals=separate_vocals.value,
                                time_range=dubbing_range,
                                use_sortformer=use_sortformer.value,
                                hf_token=hf_token.value,
                                cancel_event=operation_cancel,
                                return_language=True,
                            )
                            if analysis_result:
                                found, source_language = analysis_result
                                origin.set_value(source_language)
                        if not found:
                            message = "A análise terminou sem retornar falas. Confira o áudio, o idioma e o log de atividades."
                            record_activity(t(message))
                            ui.notify(t(message), type="warning")
                            return
                        duration = project.duration if project else await action(video_duration, source)
                        if duration is None:
                            return
                        recognized = [
                            {**row, "end": min(row["end"], duration), "reference_duration": row["end"] - row["start"]}
                            for row in found
                            if row["start"] < min(row["end"], duration)
                        ]
                        if not recognized:
                            ui.notify(t("Não foi reconhecida fala. Confira o arquivo e o idioma."), type="warning")
                            return
                        detected = len({row["speaker"] for row in recognized})
                        if count is not None and detected != count:
                            ui.notify(
                                t(
                                    "Foram identificadas {value_0} vozes. Confira os personagens nas falas.",
                                    value_0=detected,
                                ),
                                type="warning",
                            )
                        if project is None or rebuild_lines.value:
                            replacement = await action(DubbingProject, service, source, recognized, duration)
                            if replacement is None:
                                return
                            retained = {
                                (round(row["start"], 1), round(row["end"], 1), row["text"]): translation
                                for row, translation in zip(segments, dialogue, strict=True)
                                if row["start"] is not None and row["end"] is not None
                            }
                            if project:
                                projects.pop(project.id, None)
                            project = replacement
                            projects[project.id] = project
                            segments[:] = recognized
                            dialogue[:] = [
                                retained.get((round(row["start"], 1), round(row["end"], 1), row["text"]), "")
                                for row in recognized
                            ]
                            previews.clear()
                            shorter_lines.clear()
                            take_offsets.clear()
                            clear_result()
                        else:

                            def overlap(first, second):
                                return min(first["end"], second["end"]) - max(first["start"], second["start"])

                            existing = list(zip(project.rows, segments, strict=True))
                            for identifier, row in existing:
                                candidates = [candidate for candidate in recognized if overlap(row, candidate) > 0]
                                sample = (
                                    max(candidates, key=lambda candidate: overlap(row, candidate))
                                    if candidates
                                    else None
                                )
                                shared = overlap(row, sample) if sample else 0
                                if update_speakers.value and shared > 0 and not row.get("speaker_manual"):
                                    coverage = Counter()
                                    for candidate in recognized:
                                        coverage[candidate["speaker"]] += max(0, overlap(row, candidate))
                                    speaker, seconds = coverage.most_common(1)[0]
                                    if seconds > (row["end"] - row["start"]) / 2:
                                        if speaker != row["speaker"]:
                                            row["speaker"] = speaker
                                            row.pop("preferred_reference", None)
                                            row.pop("reference", None)
                                            row.pop("reference_duration", None)
                                        if not row.get("vocal_profile_manual"):
                                            matching = max(
                                                (item for item in recognized if item["speaker"] == speaker),
                                                key=lambda item: overlap(row, item),
                                            )
                                            row["vocal_profile"] = matching.get("vocal_profile", "unknown")
                                        if row.get("reference"):
                                            project.attach_reference(identifier, row)
                                clean_samples = [candidate for candidate in candidates if not candidate.get("overlap")]
                                if clean_samples and not row.get("reference"):
                                    sample = max(clean_samples, key=lambda candidate: overlap(row, candidate))
                                    row["reference"] = sample["reference"]
                                    row["reference_duration"] = sample["reference_duration"]
                                    row["reference_transcript"] = sample["text"]
                                    row["text"] = row["text"] or sample["text"]
                                    project.attach_reference(identifier, row)
                            for sample in recognized:
                                if all(
                                    overlap(row, sample) <= 0 and not same_timed_line(row, sample) for row in segments
                                ):
                                    project.add_line(sample)
                                    segments.append(sample)
                                    dialogue.append("")
                            if update_speakers.value:
                                previews.clear()
                                shorter_lines.clear()
                                clear_result()
                                update_speakers.set_value(False)
                        analyzed_language = source_language
                        if original_timeline:
                            original_timeline.set_tracks(original=[caption_track(t("Transcrição original"), segments)])
                        update_progress(
                            1,
                            "Legenda analisada; falas prontas para tradução."
                            if subtitle_path
                            else "Transcrição concluída; falas prontas para tradução.",
                        )
                    finally:
                        end_progress()
                        status.set_text("")
                        set_busy(False)

                def open_analysis():
                    if busy or source is None:
                        return
                    analysis_mode["subtitles"] = False
                    subtitle_note.set_visibility(False)
                    rebuild_lines.set_value(False)
                    rebuild_lines.set_visibility(bool(project and segments and not any(project.takes.values())))
                    speaker_dialog.open()

                def open_subtitle_analysis():
                    if busy or source is None or subtitle_state.get("path") is None:
                        return
                    if project and any(project.takes.values()):
                        ui.notify(
                            t(
                                "Esta dublagem já tem áudios gerados. Salve e use “Nova dublagem” para importar a legenda sem perder esses áudios."
                            ),
                            type="warning",
                        )
                        return
                    analysis_mode["subtitles"] = True
                    subtitle_note.set_visibility(True)
                    rebuild_lines.set_value(bool(project and segments))
                    rebuild_lines.set_visibility(bool(project and segments))
                    speaker_dialog.open()

                async def start_analysis(automatic=False):
                    if automatic:
                        expected_voices.set_value(None)
                    elif expected_voices.value is None or expected_voices.value < 1 or expected_voices.value % 1:
                        ui.notify(t("Informe uma quantidade inteira de personagens."), type="warning")
                        return
                    speaker_dialog.close()
                    subtitle_path = subtitle_state.get("path") if analysis_mode["subtitles"] else None
                    analysis_mode["subtitles"] = False
                    await transcribe(subtitle_path=subtitle_path)

                with ui.dialog() as speaker_dialog, ui.card().classes("studio-card w-full max-w-md"):
                    ui.label(t("Quantos personagens falam nesta cena?")).classes("text-lg font-semibold")
                    subtitle_note = ui.label(
                        t("A legenda define o texto e os tempos; o áudio será usado somente para identificar as vozes.")
                    ).classes("studio-muted")
                    subtitle_note.set_visibility(False)
                    expected_voices = ui.number(t("Quantidade de personagens"), min=1, step=1).props("outlined")
                    rebuild_lines = ui.checkbox(
                        t("Recriar em falas curtas. Os trechos divididos precisam de nova tradução.")
                    )
                    with ui.row():
                        ui.button(t("Analisar com essa quantidade"), on_click=start_analysis).props("no-caps")
                        ui.button(t("Detectar pelo áudio"), on_click=lambda: start_analysis(automatic=True)).props(
                            "outline no-caps"
                        )
                        ui.button(t("Cancelar"), on_click=speaker_dialog.close).props("flat no-caps")
                recover_missing = ui.checkbox(t("Revisar trechos sem transcrição"), value=True)
                separate_vocals = ui.checkbox(t("Separar voz da música e dos efeitos antes de transcrever"))
                ui.label(t("A prévia e a exportação misturam a dublagem com o fundo separado.")).classes(
                    "studio-muted"
                ).bind_visibility_from(separate_vocals, "value")
                update_speakers = ui.checkbox(t("Atualizar personagens das falas existentes"))
                update_speakers.set_visibility(False)
                with ui.row().classes("w-full items-center gap-2"):
                    analyze = ui.button(t("Transcrever e separar vozes"), icon="subtitles", on_click=open_analysis)
                    subtitle_button = ui.button(
                        t("Usar legenda e separar vozes"),
                        icon="description",
                        on_click=lambda: open_subtitle_analysis(),
                    ).props("outline no-caps")
                    subtitle_button.disable()
                analysis_hint = ui.label(
                    t("Sem legenda: transcreva pelo áudio. Para usar um roteiro existente, envie um arquivo SRT/VTT.")
                ).classes("studio-muted")
                analyze.disable()
                status = ui.label("").classes("studio-muted")
                with ui.row().classes("w-full items-center gap-3"):
                    range_status = ui.label(t("Dublagem do vídeo inteiro")).classes("studio-muted")
                    ui.button(t("Usar vídeo inteiro"), icon="restart_alt", on_click=dub_full_video).props(
                        "flat no-caps"
                    )
                ui.label(
                    t(
                        "Para escolher só uma parte, arraste na faixa “Trecho para dublar” da linha do tempo abaixo do vídeo."
                    )
                ).classes("studio-muted")

            source_preview = ui.card().classes("studio-card w-full")
            source_preview.set_visibility(False)

            with ui.card().classes("studio-card w-full") as adr_controls:
                ui.label(t("Estúdio de gravação humana (ADR)")).classes("text-lg font-semibold")

                async def ensure_project():
                    nonlocal project
                    if source is None:
                        return None
                    if project is None:
                        duration = await action(video_duration, source)
                        if duration is None:
                            return None
                        project = await action(DubbingProject, service, source, [], duration)
                        if project is not None:
                            projects[project.id] = project
                    return project

                async def add_line():
                    if busy or source is None:
                        return
                    set_busy(True)
                    try:
                        current = await ensure_project()
                        if current is None:
                            return
                        start = min(current.duration - 0.001, max((row["end"] or 0 for row in segments), default=0))
                        end = min(current.duration, start + 3)
                        row = {"start": max(0, round(start, 3)), "end": end, "text": "", "speaker": 1}
                        current.add_line(row)
                        segments.append(row)
                        dialogue.append("")
                    finally:
                        set_busy(False)

                async def prepare_guide():
                    if busy or source is None:
                        return
                    set_busy(True)
                    begin_progress("Separando música e efeitos do áudio original…")
                    try:
                        current = await ensure_project()
                        if current:
                            track = await action(current.guide)
                            if track:
                                recorder.set_background(current.url(track))
                                ui.notify(t("Guia M&E pronto."), type="positive")
                    finally:
                        end_progress()
                        set_busy(False)

                def update_takes():
                    save_draft()
                    review.refresh()

                recorder = ADRRecorder(t, lambda event: set_busy(bool(event.args)), update_takes).classes("w-full")
                with ui.row():
                    add_line_button = ui.button(t("Adicionar fala"), icon="add", on_click=add_line)
                    guide_button = ui.button(t("Preparar guia M&E"), icon="headphones", on_click=prepare_guide).props(
                        "outline"
                    )
                    add_line_button.disable()
                    guide_button.disable()

            with ui.card().classes("studio-card w-full"):
                ui.label(t("Tradução e modelo de dublagem")).classes("text-lg font-semibold")
                with ui.row().classes("w-full") as ai_settings:
                    destination = ui.select(LANGUAGES, value="en", label=t("Idioma da dublagem")).props("outlined")
                    translation_provider = ui.select(
                        {"nllb": t("NLLB · tradução local"), "gemini": t("Gemini · tradução do roteiro")},
                        value="nllb",
                        label=t("Modelo de tradução"),
                    ).props("outlined")
                    output_model = ui.select(
                        {
                            **service.model_choices(),
                            gemini_tts.MODEL_ID: t("Gemini TTS · vozes expressivas"),
                            google_cloud_tts.MODEL_ID: t("Google Cloud Text-to-Speech"),
                        },
                        value=chatterbox.MODEL_ID,
                        label=t("Modelo de dublagem"),
                    ).props("outlined")
                line_ai_provider = (
                    ui.select(
                        {"gemini": "Gemini", "openai": "GPT (OpenAI)"},
                        value="gemini",
                        label=t("Assistente para tradução de uma fala"),
                    )
                    .props("outlined")
                    .classes("w-72")
                )
                line_ai_provider.set_visibility(not human)
                ui.label(
                    t(
                        "O texto da fala e a pergunta são enviados ao provedor escolhido. Use as chaves salvas no Console de IA."
                    )
                ).classes("studio-muted text-sm")
                ui.label(t("Gemini TTS envia a fala traduzida e a direção de voz ao Google.")).classes(
                    "studio-muted"
                ).bind_visibility_from(output_model, "value", lambda value: value == gemini_tts.MODEL_ID)
                with (
                    ui.column()
                    .classes("w-full gap-1")
                    .bind_visibility_from(output_model, "value", lambda value: value in qwen3_tts.MODEL_IDS)
                ):
                    qwen_x_vector_only = ui.checkbox(
                        t("Clonar só o timbre (evita sotaque do áudio original no Qwen3-TTS)"),
                        value=True,
                    )
                    ui.label(
                        t(
                            "Qwen3-TTS Base roda localmente usando o áudio de referência de cada personagem. "
                            "0.6B consome ~6–8 GB de VRAM; 1.7B exige ~12 GB."
                        )
                    ).classes("studio-muted text-sm")
                    install_qwen_button = ui.button(t("Instalar ambiente Qwen3-TTS"), icon="download").props(
                        "outline no-caps"
                    )

                    def show_qwen_install_button(event=None):
                        install_qwen_button.set_visibility(
                            output_model.value in qwen3_tts.MODEL_IDS and not qwen3_tts.installed(service.home)
                        )

                    async def setup_qwen3_tts():
                        if busy:
                            return
                        set_busy(True)
                        begin_progress("Preparando Qwen3-TTS em ambiente isolado…")
                        try:
                            installed_py = await action(
                                qwen3_tts.install,
                                service.home,
                                report=lambda message: update_progress(0, message),
                                cancel_event=operation_cancel,
                            )
                            if installed_py:
                                ui.notify(t("Qwen3-TTS instalado no ambiente isolado."), type="positive")
                                show_qwen_install_button()
                        finally:
                            end_progress()
                            set_busy(False)

                    install_qwen_button.on_click(setup_qwen3_tts)
                    output_model.on_value_change(show_qwen_install_button)
                    show_qwen_install_button()
                with (
                    ui.row()
                    .classes("w-full items-center")
                    .bind_visibility_from(output_model, "value", lambda value: value == google_cloud_tts.MODEL_ID)
                ):
                    ui.button(t("Conectar Google Cloud"), icon="cloud", on_click=lambda: cloud_dialog.open()).props(
                        "outline no-caps"
                    )
                    ui.label(
                        t("O texto e a entonação são enviados ao Google. O uso conta na cota do projeto.")
                    ).classes("studio-muted")
                with ui.dialog() as cloud_dialog, ui.card().classes("studio-card w-full max-w-lg"):
                    ui.label(t("Conectar Google Cloud")).classes("text-lg font-semibold")
                    ui.label(
                        t(
                            "Importe a chave JSON de uma conta de serviço do seu projeto ou use as credenciais ADC da máquina."
                        )
                    )
                    ui.link(
                        t("Abrir contas de serviço no Google Cloud"),
                        "https://console.cloud.google.com/iam-admin/serviceaccounts",
                        new_tab=True,
                    )
                    cloud_status = ui.label().classes("studio-muted")

                    def show_cloud_status():
                        imported = google_cloud_tts.credential_file(service).is_file()
                        cloud_status.set_text(
                            t(
                                "Chave importada neste Studio."
                                if imported
                                else "O Studio usará as credenciais ADC da máquina."
                            )
                        )
                        remove_cloud_key.set_visibility(imported)

                    async def import_cloud_key(event):
                        try:
                            if await action(google_cloud_tts.import_credentials, service, await event.file.read()):
                                show_cloud_status()
                                ui.notify(t("Chave do Google Cloud importada."), type="positive")
                        finally:
                            cloud_upload.reset()

                    async def test_cloud():
                        if busy:
                            return
                        test_cloud_button.disable()
                        set_busy(True)
                        begin_progress("Testando o Google Cloud…")
                        try:
                            if await action(google_cloud_tts.test_connection, service):
                                update_progress(1, "Áudio de teste gerado.")
                                ui.notify(t("Google Cloud conectado. O áudio de teste foi gerado."), type="positive")
                        finally:
                            end_progress()
                            set_busy(False)
                            test_cloud_button.enable()

                    def remove_cloud():
                        try:
                            google_cloud_tts.credential_file(service).unlink(missing_ok=True)
                        except OSError:
                            ui.notify(t("Não foi possível remover a chave importada."), type="negative")
                            return
                        confirm_cloud_removal.close()
                        show_cloud_status()

                    cloud_upload = (
                        ui.upload(
                            label=t("Importar chave JSON"),
                            auto_upload=True,
                            max_file_size=64 * 1024,
                            on_upload=import_cloud_key,
                        )
                        .props("accept=.json")
                        .classes("w-full")
                    )
                    ui.label(t("O teste gera uma fala curta e usa a cota do projeto.")).classes("studio-muted")
                    with ui.row():
                        test_cloud_button = ui.button(t("Testar conexão"), on_click=test_cloud).props("no-caps")
                        remove_cloud_key = ui.button(
                            t("Remover chave importada"), on_click=lambda: confirm_cloud_removal.open()
                        ).props("flat no-caps")
                        ui.button(t("Fechar"), on_click=cloud_dialog.close).props("flat no-caps")
                with ui.dialog() as confirm_cloud_removal, ui.card():
                    ui.label(t("Remover a chave salva neste Studio?"))
                    with ui.row():
                        ui.button(t("Cancelar"), on_click=confirm_cloud_removal.close).props("flat no-caps")
                        ui.button(t("Remover"), on_click=remove_cloud, color="negative").props("no-caps")
                show_cloud_status()
                with (
                    ui.column()
                    .classes("w-full gap-1")
                    .bind_visibility_from(translation_provider, "value", lambda value: value == "gemini")
                ):
                    sync_translation = ui.checkbox(t("Adaptar tradução ao ritmo da voz original"))
                    ui.label(
                        t("O roteiro é enviado ao Google. Com a adaptação ativa, o áudio original também é enviado.")
                    ).classes("studio-muted")

                def show_gemini_key():
                    gemini_options.set_visibility(
                        input_model.value == GEMINI_TRANSCRIPTION
                        or translation_provider.value == "gemini"
                        or line_ai_provider.value == "gemini"
                        or output_model.value == gemini_tts.MODEL_ID
                        or auto_fit.value
                    )

                input_model.on_value_change(show_gemini_key)
                translation_provider.on_value_change(show_gemini_key)
                line_ai_provider.on_value_change(show_gemini_key)
                output_model.on_value_change(show_gemini_key)

                treat_audio = ui.switch(t("Tratar o áudio da dublagem"), value=True)
                ui.label(t("Reduz graves indesejados, equilibra o volume e controla picos da voz.")).classes(
                    "studio-muted"
                )

                async def check_profiles():
                    if busy or source is None or not segments:
                        return
                    set_busy(True)
                    begin_progress("Conferindo perfis no áudio original…")
                    try:
                        checks = await action(
                            check_vocal_profiles,
                            service,
                            source,
                            [dict(row) for row in segments],
                            on_progress=update_progress,
                            cancel_event=operation_cancel,
                        )
                        if checks is not None:
                            for row, check in zip(segments, checks, strict=True):
                                row["vocal_check"] = check
                            update_progress(1, "Perfis vocais conferidos.")
                    finally:
                        end_progress()
                        set_busy(False)

                def cloud_audio(identifier, index, transcript_issue):
                    payload = voice_request(index)
                    if not payload["text"].strip():
                        return None, ""
                    if needs_translation_review(segments[index], payload["text"], transcript_issue):
                        return None, "Revisar texto"
                    try:
                        clip, active = project.cloud_voice(identifier, VoiceRequest(**payload))
                        if clip:
                            path, duration = clip
                            clip = (f"{project.url(path)}?v={path.stat().st_mtime_ns}", duration)
                    except (OSError, ValueError):
                        return None, "Pendente"
                    return clip, "Gerando…" if active else "OK" if clip else "Pendente"

                def refresh_cloud_cards():
                    nonlocal last_cloud_revision
                    if project is None or not cloud_cards:
                        return
                    revision = project.id, project.voice_revision
                    if revision == last_cloud_revision:
                        return
                    last_cloud_revision = revision
                    for identifier, (index, issue, update) in cloud_cards.items():
                        update(*cloud_audio(identifier, index, issue))

                def confirm_remove_line(identifier):
                    with ui.dialog() as dialog, ui.card():
                        ui.label(t("Excluir esta fala do rascunho?"))

                        async def remove():
                            if busy or identifier not in project.rows:
                                return
                            index = list(project.rows).index(identifier)
                            set_busy(True)
                            try:
                                if await action(project.remove_line, identifier):
                                    segments.pop(index)
                                    dialogue.pop(index)
                                    previews.pop(identifier, None)
                                    shorter_lines.pop(identifier, None)
                                    take_offsets.pop(identifier, None)
                                    clear_result()
                                    if original_timeline:
                                        original_timeline.set_tracks(
                                            original=[caption_track(t("Transcrição original"), segments)]
                                        )
                                    dialog.close()
                            finally:
                                set_busy(False)

                        with ui.row():
                            ui.button(t("Cancelar"), on_click=dialog.close).props("flat no-caps")
                            ui.button(t("Excluir fala"), on_click=remove, color="negative").props("no-caps")
                    dialog.open()

                @ui.refreshable
                def review():
                    cloud_cards.clear()
                    if not segments or project is None:
                        return
                    reference_segments = [row for row in segments if row.get("reference") and not row.get("overlap")]
                    using_gemini_tts = output_model.value in GEMINI_VOICE_MODELS
                    if not human and reference_segments and not using_gemini_tts:
                        ui.label(t("Referências por personagem")).classes("text-lg font-semibold")

                    @ui.refreshable
                    def references():
                        with ui.row().classes("w-full"):
                            for speaker, segment in speaker_references(reference_segments).items():
                                with ui.column():
                                    ui.label(t("Personagem {value_0}", value_0=speaker))
                                    candidates = {
                                        index: srt_time(row["start"] or 0)[:-4] + " · " + row["text"][:45]
                                        for index, row in enumerate(segments)
                                        if row["speaker"] == speaker and row.get("reference")
                                    }
                                    player = ui.audio(str(segment["reference"])).classes("max-w-full")

                                    def choose(event, actor=speaker, audio=player):
                                        selected = segments[event.value]
                                        for row in segments:
                                            if row["speaker"] == actor:
                                                row["preferred_reference"] = row is selected
                                        audio.set_source(str(selected["reference"]))
                                        save_draft()
                                        review.refresh()

                                    ui.select(
                                        candidates,
                                        value=next(i for i in candidates if segments[i] is segment),
                                        label=t("Trecho de referência"),
                                        on_change=choose,
                                    ).props("outlined dense").classes("w-64").set_enabled(not busy)

                    if not human and using_gemini_tts:
                        with ui.row().classes("w-full"):
                            for speaker in sorted({row["speaker"] for row in segments}):

                                def choose_voice(event, actor=speaker):
                                    gemini_cast[actor] = event.value
                                    save_draft()
                                    clear_result()
                                    review.refresh()

                                ui.select(
                                    list(gemini_tts.VOICES),
                                    value=gemini_cast.get(speaker, gemini_tts.default_voice(speaker)),
                                    label=t("Voz do personagem {value_0}", value_0=speaker),
                                    on_change=choose_voice,
                                ).props("outlined dense").classes("w-48").set_enabled(not busy)
                    elif not human:
                        references()
                    ui.label(t("Editor e revisão de dublagem")).classes("text-lg font-semibold")

                    def change_filter(event):
                        nonlocal profile_filter
                        profile_filter = event.value
                        review.refresh()

                    statuses = Counter(profile_check_status(row) for row in segments)
                    with ui.row().classes("w-full items-center"):
                        ui.select(
                            {
                                "all": t("Todas as vozes"),
                                **{key: t(label) for key, label in PROFILE_LABELS.items()},
                                "review": t("Falas para revisar"),
                            },
                            value=profile_filter,
                            label=t("Filtrar por perfil vocal"),
                            on_change=change_filter,
                        ).props("outlined dense").set_enabled(not busy)
                        ui.button(t("Checar perfis vocais"), icon="fact_check", on_click=check_profiles).props(
                            "outline no-caps"
                        ).set_enabled(not busy)
                    if statuses["match"] + statuses["mismatch"] + statuses["unclear"]:
                        ui.label(
                            t(
                                "Checagem de perfis: {value_0} compatíveis, {value_1} divergentes, {value_2} inconclusivas.",
                                value_0=statuses["match"],
                                value_1=statuses["mismatch"],
                                value_2=statuses["unclear"],
                            )
                        ).classes("studio-muted")
                    if profile_filter == "review" and not (statuses["mismatch"] or statuses["unclear"]):
                        ui.label(t("Nenhuma fala sinalizada para revisão.")).classes("studio-muted")
                    if not human:
                        ui.button(t("Traduzir roteiro"), icon="translate", on_click=translate).set_enabled(not busy)
                        ui.button(t("Gerar prévias das falas"), icon="record_voice_over", on_click=prepare).props(
                            "outline no-caps"
                        ).set_enabled(not busy)
                        ui.label(
                            t(
                                "Falas já geradas ficam salvas e serão reutilizadas após uma falha ou ao reabrir o rascunho."
                            )
                        ).classes("studio-muted")
                    speakers = sorted({row["speaker"] for row in segments})
                    transcript_issues = transcript_warnings(segments)
                    timing_warnings = sum(1 for issue in transcript_issues if issue == "timing")
                    if timing_warnings:
                        ui.badge(
                            t(
                                "{value_0} fala(s) com duração suspeita · revise áudio e tempos antes de traduzir.",
                                value_0=timing_warnings,
                            ),
                            color="deep-orange-9",
                        )
                    options = {speaker: t("Personagem {value_0}", value_0=speaker) for speaker in speakers}
                    options[max(speakers) + 1] = t("Novo personagem")
                    with ui.row().classes("w-full items-center gap-2"):
                        bulk_speaker = (
                            ui.select(options, label=t("Personagem para as falas selecionadas"))
                            .props("outlined dense")
                            .classes("w-64")
                        )

                        def select_all_lines(event):
                            if event.value:
                                selected_lines.update(project.rows)
                            else:
                                selected_lines.clear()
                            review.refresh()

                        ui.checkbox(t("Selecionar todas"), on_change=select_all_lines).set_enabled(not busy)

                        def assign_bulk_speaker():
                            if not selected_lines or bulk_speaker.value is None:
                                return ui.notify(t("Selecione falas e um personagem."), type="warning")
                            for identifier, item in zip(project.rows, segments, strict=True):
                                if identifier in selected_lines:
                                    item["speaker"] = bulk_speaker.value
                                    item["speaker_manual"] = True
                                    item.pop("preferred_reference", None)
                                    project.attach_reference(identifier, item)
                            selected_lines.clear()
                            clear_result()
                            save_draft()
                            review.refresh()

                        ui.button(t("Atribuir em lote"), icon="group", on_click=assign_bulk_speaker).props(
                            "outline no-caps"
                        ).set_enabled(not busy)
                    indexed_rows = list(enumerate(zip(project.rows, segments, strict=True)))
                    ordered_rows = sorted(
                        indexed_rows,
                        key=lambda item: item[1][1]["start"] if item[1][1]["start"] is not None else float("inf"),
                    )
                    for number, (index, (identifier, row)) in enumerate(ordered_rows, 1):
                        if profile_filter == "review":
                            if profile_check_status(row) not in ("mismatch", "unclear"):
                                continue
                        elif profile_filter != "all" and row.get("vocal_profile", "unknown") != profile_filter:
                            continue

                        def change(field, value, i=index, item=row, key=identifier):
                            if field == "translated":
                                dialogue[i] = value or ""
                            elif field == "speaker" and value is not None:
                                item["speaker"] = value
                                item["speaker_manual"] = True
                                item.pop("preferred_reference", None)
                                project.attach_reference(key, item)
                                clear_result()
                                review.refresh()
                            elif field == "text":
                                item["text"] = value or ""
                            elif field == "include_in_dub":
                                item["include_in_dub"] = bool(value)
                                clear_result()
                            elif field == "gemini_style":
                                item["gemini_style"] = value or ""
                                clear_result()
                            elif field == "speaking_rate":
                                item["speaking_rate"] = float(value)
                                clear_result()
                            elif field == "confirm_repetition":
                                item["approved_repetition"] = [
                                    dialogue[i].strip(),
                                    item["text"],
                                    item["start"],
                                    item["end"],
                                ]
                                review.refresh()
                            elif field == "vocal_profile" and value in PROFILE_LABELS:
                                for segment_id, segment in zip(project.rows, segments, strict=True):
                                    if segment["speaker"] == item["speaker"]:
                                        segment["vocal_profile"] = value
                                        segment["vocal_profile_manual"] = True
                                        project.attach_reference(segment_id, segment)
                                review.refresh()
                            if field in ("translated", "gemini_style", "speaking_rate") and key in cloud_cards:
                                _, issue, update = cloud_cards[key]
                                update(*cloud_audio(key, i, issue))
                            save_draft()

                        async def seek(item=row):
                            if item["start"] is not None and original:
                                original.seek(item["start"])
                                if original_timeline:
                                    original_timeline.run_method("select", "original")
                                await ui.run_javascript(
                                    f"getHtmlElement({original.id})?.scrollIntoView({{block: 'nearest'}})"
                                )

                        def regenerate(i=index):
                            return regenerate_line(i)

                        def remove(identifier=identifier):
                            confirm_remove_line(identifier)

                        voice = voice_request(index)
                        preview = previews.get(identifier)
                        if preview and preview[0] != voice:
                            preview = None
                        clip = preview[1] if preview else None
                        synthesis_state = None
                        if not human and using_gemini_tts and identifier not in project.active_takes:
                            clip, synthesis_state = cloud_audio(identifier, index, transcript_issues[index])

                        def human_takes(segment_id=identifier, item=row):
                            take_panel(
                                t,
                                project,
                                segment_id,
                                item,
                                recorder,
                                take_offsets,
                                action,
                                review.refresh,
                                busy,
                                save=save_draft,
                            )

                        if not human and identifier in project.active_takes:
                            ui.badge(t("Esta fala usa um take humano na exportação."), color="teal-8")
                        basis = revision_basis(index)
                        proposal = shorter_lines.get(identifier)

                        def shorten(i=index):
                            return ask_shorter_line(i)

                        def apply_shorter(text, i=index, key=identifier, source_basis=basis):
                            if revision_basis(i) != source_basis:
                                shorter_lines.pop(key, None)
                                review.refresh()
                                ui.notify(t("A fala mudou. Peça uma nova sugestão."), type="warning")
                                return
                            dialogue[i] = text
                            shorter_lines.pop(key, None)
                            save_draft()
                            clear_result()
                            review.refresh()

                        update_synthesis = speech_card(
                            t,
                            row,
                            options,
                            dialogue[index],
                            clip,
                            number=number,
                            change=change,
                            seek=seek,
                            regenerate=regenerate,
                            busy=busy,
                            takes_panel=human_takes if human else None,
                            shorten=shorten if not human and identifier not in project.active_takes else None,
                            suggestions=proposal[1] if proposal and proposal[0] == basis else (),
                            apply=apply_shorter,
                            gemini_style=row.get("gemini_style", "") if not human and using_gemini_tts else None,
                            speaking_rate=(
                                row.get("speaking_rate", 1.0)
                                if output_model.value == google_cloud_tts.MODEL_ID
                                else None
                            ),
                            translate_line=(lambda i=index: translate_one_line(i)) if not human else None,
                            ask_about_line=(lambda question, history, i=index: ask_about_line(i, question, history))
                            if not human
                            else None,
                            chat_history=line_chats.setdefault(str(identifier), []) if not human else None,
                            synthesis_state=synthesis_state,
                            transcript_issue=transcript_issues[index],
                            remove=remove if transcript_issues[index] and not project.takes.get(identifier) else None,
                            include=row.get("include_in_dub", True),
                            selected=identifier in selected_lines,
                            select=lambda value, key=identifier: (
                                selected_lines.add(key) if value else selected_lines.discard(key),
                                review.refresh(),
                            ),
                        )
                        if update_synthesis:
                            cloud_cards[identifier] = (index, transcript_issues[index], update_synthesis)

                def voice_request(index):
                    row = segments[index]
                    if output_model.value in GEMINI_VOICE_MODELS:
                        return {
                            "text": dialogue[index],
                            "speaker": row["speaker"],
                            "language": destination.value,
                            "model": output_model.value,
                            "gemini_voice": gemini_cast.get(row["speaker"], gemini_tts.default_voice(row["speaker"])),
                            "gemini_style": row.get("gemini_style", ""),
                            **(
                                {"speaking_rate": row.get("speaking_rate", 1.0)}
                                if output_model.value == google_cloud_tts.MODEL_ID
                                else {}
                            ),
                        }
                    reference = speaker_references([item for item in segments if item.get("reference")]).get(
                        row["speaker"]
                    )
                    selected = next(
                        (
                            identifier
                            for identifier, item in zip(project.rows, segments, strict=True)
                            if item is reference
                        ),
                        None,
                    )
                    return {
                        "text": dialogue[index],
                        "speaker": row["speaker"],
                        "language": destination.value,
                        "model": output_model.value,
                        "reference_id": selected,
                        **(
                            {"qwen_x_vector_only": bool(qwen_x_vector_only.value)}
                            if output_model.value in qwen3_tts.MODEL_IDS
                            else {}
                        ),
                    }

                def requested_lines(*, skip_repetitions=False):
                    payload = []
                    issues = transcript_warnings(segments)
                    for index, (identifier, row) in enumerate(zip(project.rows, segments, strict=True)):
                        if not row.get("include_in_dub", True):
                            continue
                        if dubbing_range and (
                            row["start"] is None
                            or row["end"] is None
                            or row["start"] < dubbing_range[0]
                            or row["end"] > dubbing_range[1]
                        ):
                            continue
                        take_id = project.active_takes.get(identifier)
                        if (
                            not take_id
                            and output_model.value in GEMINI_VOICE_MODELS
                            and needs_translation_review(row, dialogue[index], issues[index])
                        ):
                            if skip_repetitions:
                                continue
                            raise ValueError("Revise ou confirme as falas sinalizadas por repetição antes de exportar.")
                        if (not take_id and not dialogue[index].strip()) or row["start"] is None or row["end"] is None:
                            raise ValueError("Preencha os tempos e a tradução de todas as falas de IA.")
                        fields = voice_request(index)
                        if take_id and not fields["text"].strip():
                            fields["text"] = row["text"]
                        payload.append(
                            ReviewLine(
                                id=identifier,
                                start=row["start"],
                                end=row["end"],
                                take_id=take_id,
                                offset_ms=take_offsets.get(identifier, 0),
                                **fields,
                            )
                        )
                    if not payload:
                        if not any(row.get("include_in_dub", True) for row in segments):
                            raise ValueError("Marque pelo menos uma fala para incluir na dublagem.")
                        raise ValueError("Nenhuma fala completa está dentro do trecho selecionado na linha do tempo.")
                    return payload

                def remember_previews(lines, clips):
                    indexes = {identifier: index for index, identifier in enumerate(project.rows)}
                    for line, clip in zip((line for line in lines if line.take_id is None), clips, strict=True):
                        previews[line.id] = (voice_request(indexes[line.id]), clip)

                def revision_basis(index):
                    row = segments[index]
                    return (row["text"], dialogue[index], destination.value, row["start"], row["end"])

                async def ask_shorter_line(index):
                    if busy:
                        return
                    original_text, translated, language, start, end = revision_basis(index)
                    if not translated.strip() or start is None or end is None or end <= start:
                        return ui.notify(
                            t("Preencha o texto traduzido e confira o início e o fim desta fala."), type="warning"
                        )
                    if not service.read().get("offline") and not (
                        gemini_key.value.strip() or service.review_key_active("gemini")
                    ):
                        gemini_options.set_visibility(True)
                        gemini_key.run_method("focus")
                        await ui.run_javascript(f"getHtmlElement({gemini_key.id})?.scrollIntoView({{block: 'center'}})")
                        return ui.notify(t("Informe a chave da API do provedor escolhido."), type="warning")
                    identifier = list(project.rows)[index]
                    clip = previews.get(identifier)
                    measured = clip[1][1] if clip and clip[0] == voice_request(index) else None
                    context = [dialogue[i] for i in (index - 1, index + 1) if 0 <= i < len(dialogue) and dialogue[i]]
                    basis = revision_basis(index)
                    shorter_lines.pop(identifier, None)
                    begin_progress("Buscando uma fala mais curta…")
                    set_busy(True)
                    try:
                        variants = await action(
                            shorten_dubbing_line,
                            service,
                            original_text,
                            translated,
                            language,
                            end - start,
                            measured,
                            gemini_key=gemini_key.value,
                            context=context,
                        )
                        if variants:
                            shorter_lines[identifier] = (basis, variants)
                        elif variants == []:
                            ui.notify(
                                t("O Gemini não encontrou uma versão mais curta com o mesmo sentido."), type="warning"
                            )
                    finally:
                        end_progress()
                        set_busy(False)

                async def regenerate_line(index):
                    if not segments[index].get("include_in_dub", True):
                        return ui.notify(t("Ative 'Incluir na dublagem' antes de gerar esta fala."), type="warning")
                    if busy or not dialogue[index].strip():
                        return ui.notify(t("Preencha a tradução desta fala."), type="warning")
                    identifier = list(project.rows)[index]
                    payload = voice_request(index)
                    if payload["model"] in GEMINI_VOICE_MODELS and needs_translation_review(
                        segments[index], payload["text"], transcript_warnings(segments)[index]
                    ):
                        return ui.notify(
                            t("Revise ou confirme a repetição nesta fala antes de gerar o áudio."), type="warning"
                        )
                    try:
                        request = VoiceRequest(**payload)
                    except ValueError as error:
                        return ui.notify(t(str(error)), type="warning")
                    begin_progress("Gerando áudio desta fala…")
                    set_busy(True)
                    try:
                        generated = await action(
                            project.regenerate,
                            identifier,
                            request,
                            gemini_key=gemini_key.value,
                            on_progress=update_progress,
                            cancel_event=operation_cancel,
                        )
                        if generated:
                            previews[identifier] = (payload, generated)
                            clear_result()
                            ui.notify(t("Áudio desta fala gerado."), type="positive")
                    finally:
                        end_progress()
                        set_busy(False)
                    if generated:
                        review.refresh()

                async def prepare():
                    if busy:
                        return
                    try:
                        lines = requested_lines(skip_repetitions=True)
                    except ValueError as error:
                        return ui.notify(t(str(error)), type="warning")
                    skipped = len(segments) - len(lines)
                    if skipped:
                        ui.notify(
                            t("{value_0} falas ficaram para revisão de repetição.", value_0=skipped), type="warning"
                        )
                    if not lines:
                        return
                    render_status.set_text(t("Gerando prévias das falas…"))
                    begin_progress("Gerando prévias das falas…")
                    set_busy(True)
                    try:
                        generated = await action(
                            project.prepare,
                            lines,
                            gemini_key=gemini_key.value,
                            on_progress=update_progress,
                            cancel_event=operation_cancel,
                        )
                        if generated:
                            remember_previews(lines, generated)
                    finally:
                        end_progress()
                        render_status.set_text("")
                        set_busy(False)

                def current_translation_key():
                    return (origin.value, destination.value, tuple(row["text"] for row in segments))

                async def translate():
                    nonlocal translation_key
                    if busy or not segments:
                        return
                    if origin.value != analyzed_language:
                        ui.notify(t("Transcreva novamente após alterar o idioma original."), type="warning")
                        return
                    key = current_translation_key()
                    render_status.set_text(t("Traduzindo o roteiro…"))
                    set_busy(True)
                    begin_progress("Traduzindo o roteiro…")
                    try:
                        translated = await action(
                            translate_dialogue,
                            service,
                            [dict(row) for row in segments],
                            key[0],
                            key[1],
                            provider=translation_provider.value,
                            gemini_key=gemini_key.value if translation_provider.value == "gemini" else "",
                            timing_source=source
                            if translation_provider.value == "gemini" and sync_translation.value
                            else None,
                        )
                        if translated:
                            update_progress(1, "Roteiro traduzido.")
                            dialogue[:] = translated
                            translation_key = key
                            if translation_provider.value == "gemini" and sync_translation.value:
                                auto_fit.set_value(True)
                            clear_result()
                    finally:
                        end_progress()
                        render_status.set_text("")
                        set_busy(False)

                def neighboring_lines(index):
                    return [
                        segments[position]["text"]
                        for position in (index - 1, index + 1)
                        if 0 <= position < len(segments)
                    ]

                async def translate_one_line(index):
                    if busy or not segments:
                        return None
                    if origin.value != analyzed_language:
                        ui.notify(t("Transcreva novamente após alterar o idioma original."), type="warning")
                        return None
                    provider = line_ai_provider.value
                    set_busy(True)
                    begin_progress("Traduzindo somente esta fala…")
                    try:
                        translated = await action(
                            translate_dubbing_line,
                            service,
                            segments[index]["text"],
                            origin.value,
                            destination.value,
                            provider,
                            neighboring_lines(index),
                            gemini_key.value if provider == "gemini" else "",
                            available_seconds=segments[index]["end"] - segments[index]["start"],
                        )
                        if translated:
                            dialogue[index] = translated
                            clear_result()
                            update_progress(1, "Fala traduzida.")
                    finally:
                        end_progress()
                        set_busy(False)
                    if translated:
                        save_draft()
                        review.refresh()
                        return translated
                    return None

                async def ask_about_line(index, question, history):
                    if busy or not segments:
                        return None
                    provider = line_ai_provider.value
                    set_busy(True)
                    begin_progress("Consultando o assistente sobre esta fala…")
                    answer = None
                    try:
                        answer = await action(
                            ask_about_dubbing_line,
                            service,
                            question,
                            segments[index]["text"],
                            dialogue[index],
                            origin.value,
                            destination.value,
                            provider,
                            neighboring_lines(index),
                            history,
                            gemini_key.value if provider == "gemini" else "",
                        )
                        if answer:
                            history.extend(({"role": "user", "text": question}, {"role": "assistant", "text": answer}))
                            del history[:-8]
                            update_progress(1, "Resposta recebida.")
                    finally:
                        end_progress()
                        set_busy(False)
                    if answer:
                        save_draft()
                    return answer

                def mix_request():
                    return ExportRequest(
                        lines=requested_lines(),
                        background_volume=int(background.value),
                        background_music_id=background_music.value,
                        background_music_volume=int(music_volume.value),
                        auto_duck=auto_duck.value,
                        voice_volume=int(voice_volume.value),
                        auto_speed=auto_speed.value,
                        treat_audio=treat_audio.value,
                        treat_human=treat_human.value,
                        latency_ms=int(latency.value),
                    )

                async def fit_request(request):
                    originals = {
                        identifier: row["text"] for identifier, row in zip(project.rows, segments, strict=True)
                    }
                    if not service.read().get("offline") and not (
                        gemini_key.value.strip() or service.review_key_active("gemini")
                    ):
                        gemini_options.set_visibility(True)
                    return await action(
                        project.fit_preview,
                        request,
                        originals,
                        gemini_key.value,
                        on_progress=lambda value, message, **values: update_progress(value * 0.7, message, **values),
                        cancel_event=operation_cancel,
                    )

                async def keep_adjustments(before, after):
                    previous = {line.id: line.text for line in before.lines}
                    positions = {identifier: index for index, identifier in enumerate(project.rows)}
                    changed = [line for line in after.lines if line.text != previous[line.id]]
                    for line in changed:
                        dialogue[positions[line.id]] = line.text
                        shorter_lines.pop(line.id, None)
                    if changed:
                        save_draft()
                        ui.notify(
                            t("Falas encurtadas automaticamente: {value_0}", value_0=len(changed)), type="positive"
                        )
                    cached = await action(project.prepare, after.lines, gemini_key=gemini_key.value)
                    if cached:
                        remember_previews(after.lines, cached)

                async def render(*, preview):
                    if busy or project is None:
                        return
                    try:
                        request = mix_request()
                    except ValueError as error:
                        return ui.notify(t(str(error)), type="warning")
                    message = "Gerando a prévia dublada…" if preview else "Mixando e exportando o vídeo…"
                    render_status.set_text(t(message))
                    begin_progress(message)
                    set_busy(True)
                    try:
                        fitting = preview and auto_fit.value
                        adjusted_request = await fit_request(request) if fitting else request
                        if adjusted_request is None:
                            render_status.set_text("")
                            return

                        def render_progress(value, message, **values):
                            update_progress(0.70 + value * 0.30 if fitting else value, message, **values)

                        finished = await action(
                            project.export,
                            adjusted_request,
                            preview=preview,
                            gemini_key=gemini_key.value,
                            on_progress=render_progress,
                            cancel_event=operation_cancel,
                        )
                        if finished:
                            video, captions, captions_data = finished
                            await keep_adjustments(request, adjusted_request)
                            base_request = adjusted_request

                            async def adapt_montage():
                                nonlocal base_request
                                if not auto_fit.value:
                                    return ()
                                try:
                                    latest = mix_request()
                                except ValueError as error:
                                    ui.notify(t(str(error)), type="warning")
                                    return None
                                begin_progress("Ajustando a dublagem para a prévia editada…")
                                try:
                                    fitted = await fit_request(latest)
                                    if fitted is None:
                                        return None
                                    if fitted == base_request:
                                        return ()
                                    updated = await action(
                                        project.export,
                                        fitted,
                                        preview=True,
                                        gemini_key=gemini_key.value,
                                        on_progress=lambda value, message, **values: update_progress(
                                            0.70 + value * 0.30, message, **values
                                        ),
                                        cancel_event=operation_cancel,
                                    )
                                    if updated:
                                        await keep_adjustments(latest, fitted)
                                        base_request = fitted
                                    return updated
                                finally:
                                    end_progress()

                            result.clear()
                            with result:
                                if any(row.get("preview_overflow") for row in captions_data):
                                    ui.label(
                                        t(
                                            "Algumas falas foram cortadas nesta prévia. Ajuste os trechos destacados antes de exportar."
                                        )
                                    ).classes("text-amber-900")
                                if video.suffix == ".mp4":
                                    video_editor(
                                        service,
                                        action,
                                        video,
                                        captions,
                                        captions_data,
                                        project.duration,
                                        set_busy,
                                        lambda: busy,
                                        source=source,
                                        transcript=segments,
                                        download_original=not preview,
                                        adapt_preview=adapt_montage,
                                        auto_fit=auto_fit,
                                    )
                                else:
                                    ui.button(t("Baixar vídeo dublado"), on_click=lambda: ui.download.file(video))
                                    ui.button(t("Baixar SRT"), on_click=lambda: ui.download.file(captions))
                                    ui.button(
                                        t("Enviar para limpar áudio"),
                                        icon="graphic_eq",
                                        on_click=lambda path=video: ui.navigate.to(
                                            audio_cleanup_handoff_url(service, video=path)
                                        ),
                                    ).props("outline no-caps")
                                    ui.button(
                                        t("Enviar ao editor de vídeo"),
                                        icon="video_library",
                                        on_click=lambda: send_to_video_editor(
                                            service,
                                            action,
                                            [(video, t("Vídeo dublado"))]
                                            + ([(captions, t("Legendas"))] if captions.stat().st_size else []),
                                            t("Vídeo dublado"),
                                        ),
                                    ).props("outline no-caps")
                            render_status.set_text(
                                t("Prévia dublada pronta." if preview else "Vídeo dublado pronto para baixar.")
                            )
                        else:
                            render_status.set_text("")
                    finally:
                        end_progress()
                        set_busy(False)

                async def render_preview():
                    await render(preview=True)

                async def export_video():
                    await render(preview=False)

                review()
                destination.on_value_change(lambda: review.refresh())
                output_model.on_value_change(lambda: review.refresh())
                qwen_x_vector_only.on_value_change(lambda: review.refresh())
                with ui.card().classes("studio-card w-full") as mix:
                    ui.label(t("Mixagem e exportação")).classes("text-lg font-semibold")
                    has_demucs = bool(demucs_command(service))
                    ui.label(t("Áudio de fundo (música e efeitos)"))
                    background = ui.slider(min=0, max=100, value=70 if has_demucs else 0).props("label-always")
                    if not has_demucs:
                        ui.label(t("Instale o Demucs para preservar música e efeitos ou deixe o fundo em 0%.")).classes(
                            "studio-muted"
                        )
                    ui.label(t("Voz dublada"))
                    voice_volume = ui.slider(min=0, max=200, value=100).props("label-always")
                    music_rows = list_music(service)
                    music_options = {row["id"]: row["name"] for row in music_rows}
                    background_music = (
                        ui.select(
                            music_options,
                            value=next(iter(music_options), None),
                            label=t("Música da biblioteca como fundo"),
                        )
                        .props("outlined clearable")
                        .classes("w-full")
                    )
                    music_volume = ui.slider(min=0, max=100, value=20, step=1).props("label-always")
                    auto_duck = ui.checkbox(t("Reduzir automaticamente a música durante as falas"), value=True)

                    async def delete_background_music():
                        if not background_music.value:
                            return ui.notify(t("Selecione uma música para apagar."), type="warning")
                        removed = await action(delete_music, service, background_music.value)
                        if removed:
                            options = {row["id"]: row["name"] for row in list_music(service)}
                            background_music.set_options(options, value=next(iter(options), None))
                            ui.notify(t("Música removida da biblioteca: {value_0}", value_0=removed), type="positive")

                    with ui.row().classes("w-full gap-2"):
                        ui.button(
                            t("Apagar música selecionada"), icon="delete", on_click=delete_background_music
                        ).props("flat no-caps color=negative")
                        ui.button(
                            t("Gerenciar biblioteca"),
                            icon="library_music",
                            on_click=lambda: ui.navigate.to("/music-library"),
                        ).props("flat")
                    auto_speed = ui.checkbox(
                        t("Ajustar velocidade automaticamente para caber no tempo da fala"), value=True
                    )
                    auto_fit = ui.checkbox(t("Encurtar e sincronizar falas com Gemini na prévia"), value=False)
                    ui.label(
                        t("Ao ativar, o texto das falas longas é enviado ao Gemini. O áudio é regerado no Studio.")
                    ).classes("studio-muted")
                    auto_fit.on_value_change(show_gemini_key)
                    treat_human = ui.checkbox(
                        t("Aplicar tratamento de voz nas gravações humanas (redução de ruído e nivelamento)"),
                        value=True,
                    )
                    with ui.column().classes("w-full") as latency_group:
                        ui.label(t("Compensação de latência global (ms)"))
                        latency = ui.slider(min=-300, max=300, step=1, value=0).props("label-always")
                    with ui.row().classes("w-full"):
                        preview_button = ui.button(
                            t("Gerar prévia dublada"), icon="play_circle", on_click=render_preview
                        )
                        preview_button.props("outline no-caps")
                        export_button = ui.button(t("Exportar vídeo dublado"), icon="movie", on_click=export_video)
                mix.set_visibility(False)
                render_status = ui.label("").classes("studio-muted")
                result = ui.column().classes("w-full")

            with ui.page_sticky(position="bottom-right", x_offset=16, y_offset=16) as activity_sticky:
                with ui.card().classes("studio-card w-96 max-w-[calc(100vw-2rem)] gap-2 shadow-lg") as activity_card:
                    activity_card.style(
                        "resize: both; overflow: hidden; min-width: 20rem; min-height: 0; "
                        "width: min(24rem, calc(100vw - 1rem)); height: auto; "
                        "max-width: calc(100vw - 1rem); max-height: calc(100vh - 1rem); "
                        "display: flex; flex-direction: column;"
                    )
                    with ui.row().classes("w-full items-center justify-between gap-2"):
                        move_console = (
                            ui.button(icon="drag_indicator")
                            .props("flat round dense")
                            .tooltip(t("Arraste para mover o console"))
                        )
                        console_toggle = ui.button(
                            t("Console de atividades"), icon="terminal", on_click=toggle_activity_panel
                        ).props("flat no-caps")
                        console_progress_label = ui.label(t("Aguardando atividade.")).classes(
                            "font-medium text-xs flex-1"
                        )
                        cancel_button = (
                            ui.button(icon="stop_circle", on_click=lambda: cancel_operation())
                            .props("round flat color=negative")
                            .tooltip(t("Encerrar processo"))
                        )
                        cancel_button.set_visibility(False)
                    console_progress_bar = ui.linear_progress(value=0).classes("w-full")
                    with ui.column().classes("w-full gap-2 min-h-0 overflow-hidden") as activity_panel:
                        activity_panel.style("flex: 1 1 auto;")
                        with ui.row().classes("w-full items-center justify-between"):
                            ui.label(t("Detalhes da atividade")).classes("font-semibold")
                            with ui.row().classes("items-center gap-1"):
                                cancel_button_panel = ui.button(
                                    t("Encerrar processo"), icon="stop_circle", on_click=cancel_operation
                                ).props("outline no-caps color=negative")
                                cancel_button_panel.set_visibility(False)
                                ui.button(t("Limpar log"), icon="delete_sweep", on_click=clear_activity).props(
                                    "flat no-caps"
                                )
                        activity_summary = ui.label().classes("studio-muted")
                        with ui.scroll_area().classes(
                            "w-full h-64 rounded-lg p-3 font-mono text-sm"
                        ) as activity_scroll:
                            activity_scroll.style(
                                "background: #020617; color: #ccfbf1; border: 1px solid #334155; "
                                "scrollbar-gutter: stable;"
                            )
                            activity_log = ui.column().classes("w-full gap-1")
                    activity_panel.set_visibility(False)

            def enable_console_drag():
                ui.run_javascript(
                    f"""(() => {{
                        const root = getHtmlElement('{activity_sticky.id}');
                        const handle = getHtmlElement('{move_console.id}');
                        const card = getHtmlElement('{activity_card.id}');
                        if (!root || !handle || !card || root.dataset.f5DragReady) return;
                        root.dataset.f5DragReady = '1';
                        root.style.setProperty('position', 'fixed', 'important');
                        root.style.setProperty('right', 'auto', 'important');
                        root.style.setProperty('bottom', 'auto', 'important');
                        root.style.setProperty('transform', 'none', 'important');
                        root.style.zIndex = '5000';
                        handle.style.cursor = 'move';
                        handle.style.touchAction = 'none';
                        const storageKey = 'f5-studio-dubbing-console-position';
                        const clamp = (value, limit) => Math.max(8, Math.min(value, Math.max(8, limit - 8)));
                        const persistLayout = (left, top) => {{
                            const size = card.getBoundingClientRect();
                            let previous = null;
                            try {{ previous = JSON.parse(localStorage.getItem(storageKey) || 'null'); }} catch (_) {{}}
                            const height = card.dataset.f5PanelOpen === '1' ? size.height : previous?.height;
                            localStorage.setItem(storageKey, JSON.stringify({{left, top, width:size.width, height}}));
                        }};
                        const place = (left, top, persist = false) => {{
                            const rect = root.getBoundingClientRect();
                            left = clamp(left, window.innerWidth - rect.width);
                            top = clamp(top, window.innerHeight - rect.height);
                            root.style.setProperty('left', left + 'px', 'important');
                            root.style.setProperty('top', top + 'px', 'important');
                            if (persist) persistLayout(left, top);
                        }};
                        let saved = null;
                        try {{ saved = JSON.parse(localStorage.getItem(storageKey) || 'null'); }} catch (_) {{}}
                        if (Number.isFinite(saved?.width)) card.style.width = Math.max(320, saved.width) + 'px';
                        card.dataset.f5PanelOpen = '0';
                        const rect = root.getBoundingClientRect();
                        place(Number.isFinite(saved?.left) ? saved.left : window.innerWidth - rect.width - 16,
                              Number.isFinite(saved?.top) ? saved.top : window.innerHeight - rect.height - 16);
                        let drag = null;
                        handle.addEventListener('pointerdown', event => {{
                            if (event.button !== 0) return;
                            event.preventDefault();
                            const box = root.getBoundingClientRect();
                            drag = {{x: event.clientX, y: event.clientY, left: box.left, top: box.top}};
                            handle.setPointerCapture(event.pointerId);
                        }});
                        handle.addEventListener('pointermove', event => {{
                            if (drag) place(drag.left + event.clientX - drag.x, drag.top + event.clientY - drag.y);
                        }});
                        const finish = () => {{
                            if (!drag) return;
                            const box = root.getBoundingClientRect();
                            place(box.left, box.top, true);
                            drag = null;
                        }};
                        handle.addEventListener('pointerup', finish);
                        handle.addEventListener('pointercancel', finish);
                        window.addEventListener('resize', () => {{
                            const box = root.getBoundingClientRect();
                            place(box.left, box.top, true);
                        }});
                        new ResizeObserver(() => {{
                            const box = root.getBoundingClientRect();
                            place(box.left, box.top, true);
                        }}).observe(card);
                    }})()"""
                )

            ui.timer(0.2, enable_console_drag, once=True)
            record_activity(t("Console pronto."))
            refresh_activity()
            ui.timer(0.25, refresh_activity)
            progress_timer = ui.timer(0.2, redraw_progress, active=False)
            draft_settings = {
                "origin": origin,
                "input_model": input_model,
                "use_sortformer": use_sortformer,
                "expected_voices": expected_voices,
                "recover_missing": recover_missing,
                "separate_vocals": separate_vocals,
                "destination": destination,
                "translation_provider": translation_provider,
                "line_ai_provider": line_ai_provider,
                "sync_translation": sync_translation,
                "output_model": output_model,
                "qwen_x_vector_only": qwen_x_vector_only,
                "treat_audio": treat_audio,
                "background": background,
                "voice_volume": voice_volume,
                "auto_speed": auto_speed,
                "auto_fit": auto_fit,
                "treat_human": treat_human,
                "latency": latency,
            }
            restore_draft()
            show_sortformer_options()
            show_qwen_install_button()
            for control in draft_settings.values():
                control.on_value_change(lambda: save_draft())
            switch_mode(initial_human)
