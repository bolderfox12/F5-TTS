# Arquitetura de Segurança do F5 Studio

O **F5 Studio** foi projetado como um workstation **single-user local** confinado à própria máquina. Este documento resume todas as barreiras defensivas ativas no código.

## 1. Confinamento de Rede e Cabeçalhos HTTP (`src/f5_tts/studio/http_security.py`)

- **Bind estrito em loopback:** O servidor vincula exclusivamente em `127.0.0.1` (nunca `0.0.0.0`).
- **Validação de `Host` e `Origin`:** O middleware ASGI `StudioBrowserBoundary` rejeita com `400`/`403` (ou fechamento WebSocket `1008`) qualquer requisição HTTP ou WebSocket cujo cabeçalho `Host` não seja loopback (`localhost`, `127.0.0.1` ou `[::1]`) ou cujo `Origin` não coincida exatamente com `http://<host>`. Isso impede ataques de DNS rebinding e CSRF cross-origin contra o Studio local.
- **Limites de upload validados no middleware:** Todo `POST` para rotas de upload do NiceGUI exige `Content-Length` válido e respeita o limite configurado no componente (100 MB para áudios, 500 MB para vídeos, até 5 GB para checkpoints).
- **Cabeçalhos de segurança injetados em todas as respostas HTTP:**
  - `X-Content-Type-Options: nosniff`
  - `X-Frame-Options: DENY`
  - `Referrer-Policy: no-referrer`
  - `Permissions-Policy: camera=(), geolocation=(), payment=()`
  - `Cross-Origin-Resource-Policy: same-origin`

## 2. Proteção de Credenciais e Arquivos Privados

- **Permissões restritivas (`0o600` e `0o700`):**
  - O diretório do workspace (`.studio/`), `uploads/` e `outputs/` são criados com modo `0o700`.
  - Todos os arquivos de credenciais e preferências sensíveis (`review-credentials.json`, `google-cloud-tts-credentials.json`, `youtube-credentials.json` e `ai-director-v2.json`) são gravados via `StudioService._write_json(..., private=True)`, aplicando `os.chmod(..., 0o600)` antes da substituição atômica (`tempfile` + `replace`).
- **Prevenção de autopreenchimento:** Todos os campos de chave de API na interface usam `password=True` e `autocomplete=off`.
- **Isolamento de segredos:** Chaves salvas para um provedor (ex.: Gemini) nunca são enviadas para outro provedor (ex.: OpenAI ou Anthropic).

## 3. Proteção contra SSRF e Path Traversal

- **Ollama estritamente local (`script_review.py`):** `OLLAMA_HOST` aceita apenas `http://` em `localhost`, `127.0.0.1` ou `::1`, sem credenciais na URL, sem path extra e com `trust_env=False` e `follow_redirects=False`.
- **Cliente TensorRT / Triton (`tensorrt_backend.py` e `service.py`):**
  - Valida URL via `urlsplit`: aceita apenas `http`/`https` com hostname explícito, sem `user:pass@`, sem query string e sem fragmento.
  - Bloqueia endereços link-local, multicast, não especificados e endpoints de metadata de nuvem (`169.254.0.0/16`, `fe80::/10`, `169.254.169.254`, `100.100.100.200`, `metadata.google.internal`).
  - Desativa redirecionamentos (`follow_redirects=False`) e proxy de ambiente (`trust_env=False`).
  - Valida `model_name` via regex estrito `[A-Za-z0-9._-]{1,100}` sem `..`, bloqueando traversal de rota.
- **Armazenamento gerenciado (`service.py`):**
  - `delete_asset()`, `delete_voice()` e `trim_audio()` verificam via `Path.resolve()` e `is_relative_to()` que o arquivo pertence aos diretórios gerenciados do Studio (ou lista explícita `external_assets`) antes de tocar no disco.
  - Exclusões de vozes e arquivos verificam vínculos ativos em projetos de narração e histórias antes de remover.

## 4. Guardrails do Diretor de IA (`studio_ai_director.py`)

- **Limites de entrada e saída:** Mensagens limitadas a 12.000 caracteres; histórico truncado por turno; textos de ação `generate_audio` limitados a 4.000 caracteres.
- **Defesa contra Prompt Injection em ações:** O parser `parse_director_response()` valida estritamente cada tipo de `studio_action` retornado por LLMs:
  - Rotas fora de `STUDIO_ROUTES` são rejeitadas.
  - `steps` exige inteiro exato em `(16, 32, 48)` (rejeita booleanos e strings).
  - `locale` exige código presente em `INTERFACE_LANGUAGES`.
  - Identificadores de modelo são validados por regex seguro (`[A-Za-z0-9._:/-]{1,120}`).
  - Nenhuma ação destrutiva (excluir arquivos, alterar credenciais ou executar comandos de sistema) existe ou é exposta à IA.
- **Escape seguro na UI:** Atributos dinâmicos de componentes Quasar usam serialização `json.dumps` em vez de interpolação crua de strings.

## 5. Subprocessos e Carregamento de Pesos

- **Zero `shell=True`:** Todas as chamadas `subprocess.run` / `Popen` (FFmpeg, Demucs, Chatterbox, Qwen3-TTS, Sortformer) utilizam listas de argumentos e `timeout` explícito.
- **Carregamento seguro de checkpoints:** Carregadores restritos exigem `weights_only=True` ou formato `.safetensors`.

## Reporte de Vulnerabilidades

Consulte [SECURITY.md](../SECURITY.md) para o canal privado de reporte de vulnerabilidades.
