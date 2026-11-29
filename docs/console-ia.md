# Console Central de IA (Diretor do Studio)

O **Painel inicial** (`/`) traz um **Omni-Console central** capaz de gerar voz instantaneamente na GPU ou conversar com uma IA local (**Ollama**) ou na nuvem (**Gemini**, **OpenAI GPT** ou **Anthropic Claude**).

## Os 5 Modos do Console

| Modo | Como funciona | Melhor uso |
| --- | --- | --- |
| **Fala instantânea** | Sintetiza diretamente na GPU com a voz e modelo selecionados — sem esperar LLM. Inclui o botão **Melhorar com IA** para lapidar pontuação e naturalidade antes de falar. | Narrações rápidas, testes de frases e pré-escuta imediata. |
| **Assistente IA** | Conversa com contexto do Studio (vozes, modelos, etapas e rotas) e oferece botões de ação direta para navegar, ajustar parâmetros ou sintetizar falas. | Comandar o Studio por linguagem natural, tirar dúvidas e planejar produções. |
| **Criar Voz com IA** | Você descreve a ideia; a IA escreve uma fala natural sem marcações e **gera o áudio automaticamente** na GPU, tocando no Player Dock do rodapé. | Aberturas de vídeo, chamadas promocionais e ideias rápidas. |
| **Roteiro & História** | Gera roteiros fluentes ou diálogos formatados (`Personagem: fala`) prontos para leitura em voz alta ou para **Histórias e elenco**. | Vídeos de YouTube, podcasts e diálogos dramatizados. |
| **Direção de Dublagem** | Adapta traduções, ritmo, naturalidade e emoção para caber no tempo de dublagem por IA ou ADR humano. | Revisão criativa de falas dubladas. |

> **Atalhos úteis:**
> - `Ctrl+Enter` dentro do console envia ou gera fala imediatamente.
> - `Ctrl+K` em qualquer tela abre a **Paleta de Comandos** para saltar rapidamente para qualquer ferramenta.

## Configuração em 1 Clique (`Configurar IA`)

Clique no botão **Configurar IA** no rodapé do console para abrir o painel com 4 abas:

### 1. Ollama (IA Local — 100% offline e gratuito)

1. Instale e inicie o [Ollama](https://ollama.com/) na mesma máquina (porta padrão `http://127.0.0.1:11434`).
2. Baixe um modelo local, por exemplo:
   ```bash
   ollama pull qwen2.5:7b
   # ou qualquer modelo de sua preferência (llama3.1, gemma3, qwen2.5-coder, etc.)
   ```
3. No Studio, abra **Configurar IA → Ollama (Local)**, clique em **Atualizar modelos**, escolha o modelo instalado e clique em **Usar IA Local**.

> O Studio detecta apenas modelos **estritamente locais** (ignora entradas `remote_host` ou `:cloud`) e usa cache TTL de 15 segundos com timeout curto (1,5 s) para nunca travar a abertura do painel.

### 2. Google Gemini

1. Gere uma chave em [Google AI Studio](https://aistudio.google.com/apikey).
2. Em **Configurar IA → Gemini**, cole a chave, selecione o modelo (ex.: `gemini-2.5-flash` ou `gemini-2.5-pro`), clique em **Testar conexão** e depois em **Salvar e ativar**.

### 3. OpenAI (GPT)

1. Gere uma chave em [OpenAI Platform](https://platform.openai.com/api-keys).
2. Em **Configurar IA → OpenAI (GPT)**, cole a chave, selecione o modelo (ex.: `gpt-4.1-mini`, `gpt-4.1`, `gpt-4o-mini`), teste e clique em **Salvar e ativar**.

### 4. Anthropic (Claude)

1. Gere uma chave em [Anthropic Console](https://console.anthropic.com/settings/keys).
2. Em **Configurar IA → Claude**, cole a chave, selecione o modelo (ex.: `claude-sonnet-4-5`, `claude-haiku-4-5`), teste e clique em **Salvar e ativar**.

### Variáveis de Ambiente Alternativas

Se preferir não salvar chaves em `.studio/review-credentials.json`, o Studio também reconhece automaticamente:

- `OLLAMA_HOST` (somente endereços loopback `localhost`, `127.0.0.1` ou `::1`)
- `GEMINI_API_KEY` / `GEMINI_MODEL`
- `OPENAI_API_KEY` / `OPENAI_MODEL`
- `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL`

## Ações Controladas pela IA

No modo **Assistente IA**, a IA pode sugerir uma ação estruturada (executada apenas quando você clica no botão apresentado):

| Ação | Efeito | Validação de Segurança |
| --- | --- | --- |
| `navigate` | Abre uma tela específica do Studio | Rota validada na allowlist `STUDIO_ROUTES` |
| `generate_audio` | Sintetiza o texto sugerido com a voz e modelo ativos | Texto não vazio limitado a 4.000 caracteres |
| `set_steps` | Ajusta etapas do F5-TTS (`16`, `32` ou `48`) | Inteiro exato (booleanos e outros valores são descartados) |
| `set_language` | Altera o idioma da interface | Validado na tabela dos 7 idiomas oficiais |

## Modo Offline

Quando **Usar somente modelos já baixados** está ativado em **Configurações**, todas as chamadas para provedores de nuvem (Gemini, OpenAI e Anthropic) são bloqueadas automaticamente — apenas o **Ollama local** permanece disponível.
