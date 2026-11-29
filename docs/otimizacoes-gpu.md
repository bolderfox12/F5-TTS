# Otimizações de GPU e CPU

Este documento descreve caminhos de execução encontrados no código. O desempenho depende do modelo, hardware, versões de PyTorch/CUDA e parâmetros. Não há benchmark comparativo publicado nesta revisão; portanto, não são apresentados ganhos numéricos.

## F5-TTS

- `src/f5_tts/model/modules.py` tem um caminho alternativo para convolução agrupada em CUDA, FP16/BF16 e modo de avaliação. Outros casos continuam usando `nn.Conv1d`.
- `src/f5_tts/model/backbones/dit.py` empacota a entrada condicional e incondicional na CFG e mantém cache RoPE local à chamada, com limpeza em `clear_cache()`.
- `src/f5_tts/model/cfm.py` executa o sampler Euler inline em inferência CUDA sem gradientes. Tenta capturar os passos repetidos em CUDA Graph e retorna ao caminho Euler normal se a captura gerar `RuntimeError`; outros métodos continuam usando `odeint`.
- `src/f5_tts/infer/utils_infer.py` tenta carregar Vocos do cache local antes de baixar e limita a um worker o processamento concorrente de lotes quando o dispositivo é CUDA.

## Chatterbox e Qwen3-TTS

- `src/f5_tts/studio/chatterbox_backend.py` contém worker persistente e um decodificador acelerado experimental para o Chatterbox. Se as condições de captura não forem atendidas, o backend usa o decodificador original.
- `src/f5_tts/studio/qwen3_tts_backend.py` executa Qwen3-TTS em ambiente separado do Studio e comunica progresso/logs ao processo principal. A instalação e os pesos são opcionais.

## Coordenação de memória

O serviço encerra ou libera workers de modelos antes de iniciar algumas operações concorrentes. Isso ajuda a reduzir disputa por memória, mas não garante que todos os modelos caibam simultaneamente nem impede todo erro de falta de VRAM. O shutdown da aplicação também tenta encerrar os subprocessos gerenciados.

## Como comparar desempenho

Para medir uma configuração, registre GPU e VRAM, versões de Python/PyTorch/CUDA, modelo e pesos, precisão, duração do áudio, número de etapas, tempo frio e aquecido e consumo máximo de VRAM. Compare saída e qualidade além do tempo. Resultados de uma máquina não devem ser tratados como garantia para outra.
