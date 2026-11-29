# Arquitetura do F5 Studio

Este documento descreve a organização técnica do **F5 Studio**, o fluxo de dados entre interface, serviços, motores de fala/vídeo e o Diretor de IA.

## Visão Geral

```mermaid
flowchart TB
    Browser["Navegador Local (127.0.0.1:7862)"] --> Boundary["StudioBrowserBoundary\n(Host/Origin + Headers + Upload Limits)"]
    Boundary --> UI["Interface NiceGUI 4\nui_v2.py + app.py + Páginas Modulares"]
    UI --> Service["StudioService (service.py)\nLocks · Cache · Storage Atômico · i18n (7 idiomas)"]
    UI --> Director["Diretor de IA (studio_ai_director.py)\n5 Modos · Guardrails · Ações do Studio"]

    Director --> Ollama["Ollama Local\n(127.0.0.1:11434)"]
    Director --> CloudAI["APIs de Nuvem (Opcional)\nGemini · OpenAI GPT · Anthropic Claude"]

    Service --> F5["F5-TTS / E2-TTS\nCUDA Graph · FastGroupedConv1d · INT8 CPU"]
    Service --> CB["Chatterbox Multilingual V3\nDaemon Persistente · _FastT3Decoder CUDA Graph"]
    Service --> Qwen["Qwen3-TTS 0.6B / 1.7B\nWorker Isolado · Voice Clone"]
    Service --> Media["Pipeline de Mídia Local\nWhisper · Sortformer · NLLB · Demucs · FFmpeg"]
    Service --> Store[("Workspace .studio/\nworkspace.json · uploads/ · outputs/ · models/")]
```

## Mapa de Módulos (`src/f5_tts/`)

### Núcleo de Síntese e Modelos (`src/f5_tts/model/` e `src/f5_tts/infer/`)

| Arquivo | Responsabilidade |
| --- | --- |
| `model/cfm.py` | Flow Matching (`CFM`), sampler Euler inline em CUDA com captura automática de **CUDA Graph** e fallback seguro. |
| `model/backbones/dit.py` | Backbone DiT com `InputEmbedding` empacotado (`batch=2` para CFG) e cache de `RoPE` por comprimento de sequência. |
| `model/modules.py` | Camadas auxiliares incluindo `_fast_grouped_conv1d()` via `unfold` + `torch.bmm` em Tensor Cores para `ConvPositionEmbedding`. |
| `model/quantization.py` | Exportação e carregamento de checkpoints quantizados **INT8** para inferência leve em CPU. |
| `infer/utils_infer.py` | Pré-processamento de referência, carregamento de Vocos (`local_files_only=True` primeiro) e utilitários de inferência. |

### Camada do Studio (`src/f5_tts/studio/`)

| Arquivo | Responsabilidade |
| --- | --- |
| `app.py` | Entrypoint principal (`f5-tts_studio`), registro de rotas, middleware de segurança, ciclo de vida de shutdown e página `/create`. |
| `ui_v2.py` | Shell principal (temas **Escuro Pro** e **Claro Editorial**, sidebar moderna adaptativa, paleta `Ctrl+K`, seletor de 7 idiomas), **Painel Inicial** (`/` e `/hub`) com Omni-Console central, player dock fixo e páginas otimizadas (`/voices`, `/models`, `/files`, `/history`, `/settings`). |
| `studio_ai_director.py` | Diretor de IA unificado (Ollama local, Gemini, OpenAI GPT, Anthropic Claude), parsing seguro de ações `studio_action`, cache TTL de modelos locais e persistência de preferências. |
| `service.py` | Núcleo de estado e orquestração (`StudioService`): locks de exclusividade (`_operation`) e armazenamento (`_storage`), cache de `hardware()` e `workspace.json`, `os.scandir()` em `asset_inventory()`, gestão de vozes (`delete_voice`), modelos e ativos (`delete_asset`, `organize_asset`). |
| `http_security.py` | Middleware ASGI `StudioBrowserBoundary`: confinamento estrito em loopback, bloqueio cross-origin, limites de upload e cabeçalhos HTTP defensivos. |
| `chatterbox_backend.py` | Worker daemon persistente GPU para **Chatterbox Multilingual V3** com `_FastT3Decoder` (`bfloat16` + `StaticCache` + CUDA Graph) e cache LRU de condicionais. |
| `qwen3_tts_backend.py` | Integração isolada para **Qwen3-TTS 0.6B / 1.7B** com gerenciamento de worker e liberação coordenada de VRAM. |
| `local_tools.py` | Transcrição local (Whisper / faster-whisper + VAD), tradução local (NLLB-200), processamento FFmpeg e coordenação `_release_speech_model()`. |
| `video_dubbing.py`, `dubbing_review.py`, `video_dubbing_page.py` | Pipeline completo de dublagem por IA e gravação humana (ADR) com diarização Sortformer e ajuste de velocidade/sincronia. |
| `montage.py`, `montage_page.py`, `montage_assistant.py` | Editor de vídeo na timeline (cortes, legendas estilizadas, trilhas, exportação MP4/SRT). |
| `story_pages.py`, `training_pages.py`, `audio_cleanup_page.py`, `music_library.py`, `youtube_studio.py` | Fluxos especializados de histórias com elenco, treinamento guiado, separação Demucs, biblioteca musical e Estúdio YouTube. |
| `i18n.py` e `locales/messages.json` | Tradução offline completa da interface em **7 idiomas** (`pt-BR`, `en-US`, `es`, `fr`, `de`, `zh-CN`, `ja`). |
| `tensorrt_backend.py` | Cliente HTTP opcional para servidor **TensorRT-LLM / Triton** com proteção anti-SSRF. |

## Mapa de Rotas da Interface

| Rota | Seção | Descrição |
| --- | --- | --- |
| `/` e `/hub` | Painel inicial | Palco principal, Omni-Console de IA (5 modos), criação rápida, biblioteca de vozes com orbes e player dock fixo. |
| `/create` | Criar áudio | Estúdio completo de texto-para-fala e clonagem (F5-TTS, Chatterbox V3, Qwen3-TTS) com log de progresso em tempo real. |
| `/revoice` | Regravar voz | Conversão de voz mantendo entonação e ritmo do áudio original. |
| `/stories` | Histórias e elenco | Roteiros com múltiplos personagens, vozes e modelos distintos por fala. |
| `/projects` | Projetos de narração | Roteiros longos em blocos com renderização incremental e exportação de SRT/WAV. |
| `/video-dubbing` | Dublagem por IA | Transcrição, diarização Sortformer, tradução e síntese sincronizada para vídeo. |
| `/video-dubbing-human` | Dublagem humana (ADR) | Gravação de takes humanos sincronizados no navegador, combináveis com IA. |
| `/video-editor` | Editor de vídeo | Timeline visual, cortes, legendas, trilha de fundo e renderização MP4. |
| `/youtube-studio` | Estúdio YouTube | Pesquisa de referências, roteirização e planejamento de produção. |
| `/transcription` | Transcrição e legendas | Whisper local com VAD e exportação em SRT/TXT. |
| `/audio-cleanup` | Separar voz e fundo | Isolamento de voz, música e efeitos com Demucs. |
| `/audio-tools` | Ferramentas de áudio | Normalização, redução de ruído, corte de silêncio e conversão de formato. |
| `/voices` | Minhas vozes | Cadastro, pré-escuta e remoção segura de vozes salvas e referências enviadas. |
| `/models` | Meus modelos | Cadastro/remoção de checkpoints, exportação INT8 CPU e monitoramento de espaço. |
| `/training` | Treinar voz | Preparação de dataset, revisão de transcrições e fine-tuning guiado em GPU. |
| `/music-library` | Músicas de fundo | Gestão de trilhas musicais locais para dublagem e montagem. |
| `/files` | Biblioteca de arquivos | Inventário paginado com busca instantânea, corte WAV, organização em pastas e exclusão em lote. |
| `/history` | Histórico | Todas as gerações recentes em grade pesquisável com reprodução e download. |
| `/settings` | Configurações | Motor GPU/CPU, etapas (`16`/`32`/`48`), idioma da interface, gestão de modelos, pronúncia, modo offline e TensorRT. |

## Estrutura do Workspace (`.studio/`)

```text
.studio/
├── workspace.json                  # Vozes, histórico, projetos, configurações e idioma (0o600)
├── ai-director-v2.json             # Provedor e modelo preferido no Console de IA (0o600)
├── review-credentials.json         # Chaves API Gemini / OpenAI / Anthropic (0o600)
├── google-cloud-tts-credentials.json # Credenciais opcionais Google Cloud TTS (0o600)
├── youtube-credentials.json        # Chave opcional YouTube Data API (0o600)
├── uploads/                        # Áudios enviados e gravações de microfone (0o700)
├── outputs/                        # Áudios gerados, recortes, legendas e vídeos (0o700)
├── models/                         # Checkpoints e vocabulários gerenciados pelo Studio
├── interface-python315/            # Ambiente virtual principal (Python 3.15 + NiceGUI + F5-TTS)
├── chatterbox/.venv/               # Ambiente isolado do Chatterbox Multilingual V3
├── qwen3-tts/.venv/                # Ambiente isolado opcional do Qwen3-TTS
└── demucs/.venv/                   # Ambiente isolado opcional do Demucs
```
