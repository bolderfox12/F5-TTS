<div align="center">

# 🎙️ F5 Studio

**Aplicativo local para síntese de voz, dublagem de vídeo, edição na timeline e treinamento F5-TTS.**

[![Python](https://img.shields.io/badge/Python-3.11%E2%80%933.15-14b8a6?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20Graph-0ea5e9?style=flat-square&logo=pytorch&logoColor=white)](docs/otimizacoes-gpu.md)
[![NiceGUI](https://img.shields.io/badge/UI-NiceGUI%204-8b5cf6?style=flat-square)](src/f5_tts/studio/ui_v2.py)
[![Idiomas](https://img.shields.io/badge/Interface-7%20Idiomas-10b981?style=flat-square)](src/f5_tts/studio/i18n.py)
[![Licença MIT](https://img.shields.io/badge/Licen%C3%A7a-MIT-334155?style=flat-square)](LICENSE)

[Instalação rápida](#-instalação-rápida) · [Recursos](#-recursos-principais) · [Console de IA](#-console-central-de-ia) · [Documentação](#-documentação-completa) · [Segurança](#-segurança)

</div>

---

## ✨ Visão Geral

O **F5 Studio** oferece uma interface de navegador servida localmente (`http://127.0.0.1:7862`) para síntese de voz, edição e dublagem. Alguns fluxos podem usar provedores de IA em nuvem quando configurados; os motores locais opcionais incluem F5-TTS, Chatterbox e Qwen3-TTS.

A interface moderna combina um palco cinematográfico com precisão editorial focada em áudio e produtividade:

- **Temas Escuro Pro & Claro Editorial** com alternância instantânea e zero flash.
- **Omni-Console central de IA** com 5 modos: **Fala instantânea**, **Assistente IA**, **Criar Voz com IA**, **Roteiro & História** e **Direção de Dublagem** — configurável em 1 clique para **Ollama (IA Local)**, **Google Gemini**, **OpenAI (GPT)** ou **Anthropic (Claude)**.
- **Biblioteca de vozes com orbes procedurais**, pré-escuta imediata e **Player Dock fixo** no rodapé.
- **Paleta de Comandos (`Ctrl+K`)** e **7 idiomas offline** na interface (`Português`, `English`, `Español`, `Français`, `Deutsch`, `简体中文`, `日本語`).
- **Controles de segurança locais**: validação de host/origem, limites de upload e cabeçalhos HTTP defensivos. Chaves configuradas são armazenadas no workspace local; consulte [segurança](docs/seguranca.md).

---

## 🚀 Recursos Principais

### 🎤 Voz, Clonagem e Roteiros
- **Multi-motor local:** **F5-TTS / E2-TTS** (com checkpoints personalizados em português ou outros idiomas), **Chatterbox Multilingual V3** e **Qwen3-TTS (0.6B / 1.7B)**.
- **Painel inicial:** acesso às ferramentas de geração e ao Console Central de IA; a velocidade de síntese depende do modelo e do hardware.
- **Regravar voz (`/revoice`):** troque a voz de uma gravação existente preservando ritmo e entonação.
- **Histórias e elenco (`/stories`) & Projetos de narração (`/projects`):** atribua vozes e modelos diferentes por personagem, gerencie roteiros longos por blocos e exporte WAV/MP3 + legendas SRT.
- **Gestão completa de vozes e modelos (`/voices`, `/models`, `/settings`):** cadastre ou remova checkpoints diretamente, exporte cópias **INT8** leves para CPU (~4× menores) e apague vozes ou áudios de referência com proteção contra exclusão de itens em uso.

### 🎬 Vídeo, Dublagem e YouTube
- **Dublagem por IA (`/video-dubbing`):** importe vídeos de até 500 MB (MP4/MOV/MKV/WebM), transcreva com **Whisper / faster-whisper + VAD**, identifique falantes com **Sortformer**, traduza com **NLLB-200 local** ou **Gemini**, ajuste duração (até `1,30×`) e separe música/efeitos com **Demucs**.
- **Dublagem humana ADR (`/video-dubbing-human`):** grave takes humanos direto no navegador com contagem regressiva e combine com falas por IA no mesmo projeto.
- **Editor de vídeo avançado (`/video-editor`):** cortes na timeline, legendas estilizadas, mixagem com trilha de fundo e renderização MP4 via FFmpeg.
- **Estúdio YouTube (`/youtube-studio`):** organize referências, roteiros e cenas para produção de vídeos.

### 🎧 Áudio, Transcrição e Treinamento
- **Transcrição e legendas (`/transcription`):** Whisper local com detecção VAD e recuperação de falas ausentes, exportando SRT e TXT.
- **Separar voz e fundo (`/audio-cleanup`) & Ferramentas de áudio (`/audio-tools`):** Demucs, normalização `loudnorm`, redução de ruído `afftdn` e remoção de silêncio.
- **Biblioteca de arquivos (`/files`):** inventário rápido (`os.scandir`) com busca instantânea, corte WAV, organização em pastas externas e exclusão em lote.
- **Treinamento guiado (`/training`):** prepare datasets, revise transcrições com métricas de RMS/clipping, amplie vocabulário e faça fine-tuning F5-TTS em GPU NVIDIA (BF16/FP16, Adam 8-bit, multi-GPU e cache em RAM).

---

## 🤖 Console Central de IA

No topo do **Painel inicial** (`/`), clique em **Configurar IA** para conectar qualquer provedor em segundos:

| Provedor | Execução | Destaques |
| --- | --- | --- |
| **Ollama (IA Local)** | 100% local (`127.0.0.1:11434`) | Gratuito, privado, funciona em modo offline, detecção automática de modelos baixados. |
| **Google Gemini** | Nuvem (API Key) | `gemini-2.5-flash`, `gemini-2.5-pro` e modelos customizados. |
| **OpenAI (GPT)** | Nuvem (API Key) | `gpt-4.1-mini`, `gpt-4.1`, `gpt-4o-mini` e modelos customizados. |
| **Anthropic (Claude)** | Nuvem (API Key) | `claude-sonnet-4-5`, `claude-haiku-4-5` e modelos customizados. |

📖 Guia completo de modos, atalhos e variáveis de ambiente: **[docs/console-ia.md](docs/console-ia.md)**

---

## ⚡ Otimizações

O código inclui caminhos opcionais de inferência CUDA Graph, convolução agrupada otimizada e cache, além de workers isolados para alguns motores de voz. O uso e o ganho dependem do modelo, da GPU e das versões instaladas; veja a [documentação técnica](docs/otimizacoes-gpu.md).

---

## 📦 Instalação Rápida

### Requisitos de Sistema

- **Python 3.11–3.15** (recomendado **Python 3.15** para o launcher padrão)
- **Git**, **FFmpeg** e **FFprobe** no `PATH`
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** para gerenciar ambientes isolados
- *(Opcional)* **GPU NVIDIA com CUDA** para síntese ultrarrápida e treinamento guiado
- *(Opcional)* **[Ollama](https://ollama.com/)** para usar IA 100% local no Console Central
- *(Opcional)* **faster-whisper** para usar esse backend de ASR; sem ele, o Studio usa Transformers

No Ubuntu, Debian ou WSL2:

```bash
sudo apt update
sudo apt install git ffmpeg libsndfile1 build-essential
```

### Linux / WSL2

Para GPU NVIDIA, troque `--torch-backend=cpu` pelo backend CUDA compatível com seu driver (ex.: `--torch-backend=cu128` ou `--torch-backend=cu132`).

```bash
git clone https://github.com/bolderfox12/F5-TTS.git
cd F5-TTS

uv venv --python 3.15 .studio/interface-python315
uv pip install --python .studio/interface-python315/bin/python --torch-backend=cpu -e ".[studio]"
uv pip check --python .studio/interface-python315/bin/python

bash iniciar-studio.sh
```

Acesse **[http://127.0.0.1:7862](http://127.0.0.1:7862)** no navegador.

> Opções úteis do launcher:
> - `bash iniciar-studio.sh --no-browser` — inicia sem abrir aba automaticamente
> - `bash iniciar-studio.sh --port 7872` — usa outra porta local
> - `f5-tts_studio --workspace .studio` — comando CLI instalado pelo pacote

Para instalar somente o backend opcional faster-whisper no ambiente do Studio:

```bash
uv pip install --python .studio/interface-python315/bin/python "faster_whisper==0.10.1"
```

### Windows (PowerShell)

```powershell
git clone https://github.com/bolderfox12/F5-TTS.git
cd F5-TTS

uv venv --python 3.15 .studio/interface-python315
$studioPython = ".studio/interface-python315/Scripts/python.exe"
uv pip install --python $studioPython --torch-backend=cpu -e ".[studio]"
uv pip check --python $studioPython

& $studioPython -m f5_tts.studio.app --workspace .studio
```

### Ambientes Opcionais (Chatterbox V3 e Demucs)

<details>
<summary><strong>Chatterbox Multilingual V3 (voz expressiva multilíngue)</strong></summary>

```bash
uv venv --python 3.15 .studio/chatterbox/.venv
uv pip install --python .studio/chatterbox/.venv/bin/python --torch-backend=cpu \
  "torch>=2.15.0" "torchaudio>=2.10.0" \
  "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git@ab55923c27757c90cfcc407baa57dc25a7d25217"
.studio/chatterbox/.venv/bin/python -c "from chatterbox.mtl_tts import ChatterboxMultilingualTTS"
```

*(Para aceleração por CUDA Graph no Chatterbox, use o mesmo `--torch-backend=cu...` da sua GPU.)*

</details>

<details>
<summary><strong>Demucs (separação de voz, música e efeitos para dublagem)</strong></summary>

```bash
uv venv --python 3.12 .studio/demucs/.venv
uv pip install --python .studio/demucs/.venv/bin/python --torch-backend=cpu \
  "torch==2.8.0" "torchaudio==2.8.0" "demucs==4.0.1" soundfile
```

</details>

---

## 📚 Documentação Completa

| Documento | Conteúdo |
| --- | --- |
| **[Guia do F5 Studio](docs/guia-studio.md)** | Manual completo passo a passo: primeiro áudio, dublagem IA/ADR, editor de vídeo, treinamento, BigVGAN, INT8 e solução de problemas. |
| **[Arquitetura do Projeto](docs/arquitetura.md)** | Diagrama de componentes, mapa completo de módulos, mapa de rotas HTTP e estrutura do workspace `.studio/`. |
| **[Console Central de IA](docs/console-ia.md)** | Como usar os 5 modos do Omni-Console e configurar Ollama local, Gemini, OpenAI (GPT) ou Claude. |
| **[Otimizações de GPU & CPU](docs/otimizacoes-gpu.md)** | Caminhos CUDA Graph, convolução agrupada, workers de voz, coordenação de VRAM e quantização INT8. |
| **[Arquitetura de Segurança](docs/seguranca.md)** | Confinamento loopback, cabeçalhos HTTP, permissões `0o600`, proteção anti-SSRF e guardrails de IA. |
| **[Política de Segurança](SECURITY.md)** | Versões suportadas e canal privado para reporte de vulnerabilidades. |
| **[Histórico de Versões](CHANGELOG.md)** | Registro de mudanças por versão. |

---

## 🔒 Segurança

O F5 Studio roda exclusivamente em `127.0.0.1`, protege todas as rotas HTTP e WebSocket contra acesso cross-origin (`StudioBrowserBoundary`), injeta cabeçalhos defensivos (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `Cross-Origin-Resource-Policy`), grava credenciais atomicamente com permissão `0o600` e bloqueia SSRF/path traversal em integrações locais e externas.

Leia todos os detalhes em **[docs/seguranca.md](docs/seguranca.md)** e **[SECURITY.md](SECURITY.md)**.

---

## 🧪 Testes

Execute a suíte de testes unitários e de integração de rotas:

```bash
.studio/interface-python315/bin/python -m unittest \
  tests/test_dubbing_improvements.py \
  tests/test_studio.py \
  tests/test_guided_training.py -v
```

---

## 📄 Licença e Créditos

Distribuído sob a licença **[MIT](LICENSE)**. Baseado no projeto **F5-TTS** (*A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching*), estendido com o workstation **F5 Studio**, otimizações CUDA Graph, dublagem multimodal, editor de vídeo e Diretor de IA unificado.
