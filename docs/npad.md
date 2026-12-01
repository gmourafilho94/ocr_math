# NPAD (supercomputador da UFRN)

O que já se sabe (aprendido no projeto [cnn_vs_vit](https://github.com/gmourafilho94/cnn_vs_vit), nov/2026) e os testes de fumaça que faltam para este projeto.

## Como o leitor roda

O Qwen é usado **como seria usado na prática**: um servidor Ollama num contêiner, com a porta 11434 aberta, e o projeto como cliente HTTP. Prompt fixo + imagem → LaTeX. Nenhum peso é carregado pelos scripts do projeto, e o venv do cliente não tem torch.

```
[job SLURM no gpunode]                                   [qualquer lugar]
apptainer exec --nv ollama.sif ollama serve  <── HTTP ──  gerar_rascunhos.py / loop_validador.py
  qwen3.5:35b-a3b (pesos em ~/ollama_modelos)   :11434     (OLLAMA_URL)
```

- No NPAD não há Docker (sem root); o **Apptainer** roda a mesma imagem `ollama/ollama`. Fora do NPAD, `servidor/subir_ollama.sh` usa Docker.
- `npad/ambiente.sh` sobe o servidor dentro do job e derruba no fim. Se `OLLAMA_URL` já apontar para um servidor (outro nó, outra máquina), usa esse.
- **Versão do Ollama fixada** (`OLLAMA_VERSAO`, hoje 0.40.19) e **digest do modelo** gravado no meta de cada execução: a tag `qwen3.5:35b-a3b` pode mudar de conteúdo.
- **Determinismo:** `temperature 0`, `seed` fixa e `OLLAMA_NUM_PARALLEL=1` (lotes paralelos mudam a aritmética). O teste de fumaça confere se duas chamadas iguais dão a mesma saída.
- **Contexto:** o padrão do Ollama é pequeno e, se estourar, ele corta o **início** da conversa em silêncio (some a imagem). Fixado em 32768 (`OLLAMA_CONTEXT_LENGTH` no servidor e `num_ctx` no pedido).

### Driver

O driver é do kernel do nó; o contêiner leva só as bibliotecas CUDA. O Ollama traz as próprias bibliotecas e tem runner para CUDA 12, que deve funcionar com o driver 560.35 (CUDA 12.6) — a confirmar no teste 6. Se precisar de driver mais novo, ele pode ser atualizado no nó.

### Quantização

| Tag | Pesos | Observação |
|---|---|---|
| `qwen3.5:35b-a3b` | ~22 GB, Q4_K_M | padrão do Ollama |
| `qwen3.5:35b-a3b-q8_0` | ~37 GB | |
| `qwen3.5:35b-a3b-bf16` | ~72 GB | o modelo sem quantizar; aperta a cota da home |

A tag escolhida é **o modelo avaliado**: escolher no início e não trocar no meio.

## O que já se sabe do NPAD

| Item | Valor | Consequência aqui |
|---|---|---|
| Partição usada | `gpu-4-h200` (gpunode5: 2× Xeon Gold 6548N, 4× **H200 141 GB**, 700 W). A `gpu-8-h100` estava em manutenção | Qualquer quantização cabe numa placa |
| Limite de tempo | 5 dias por job (gpu-8-h100); conferir a h200 com `sinfo -p gpu-4-h200` | Folgado; as predições são gravadas uma a uma mesmo assim |
| Sistema | RHEL 8, `python3` = 3.6 | Cliente com **uv** e Python 3.12 |
| Cota da home | **100 GB** (flexível) | Imagem do Ollama (~3 GB) + pesos (22–72 GB). Conferir o que sobrou do cnn_vs_vit (`.npy` de 79 GB, dataset de 13,5 GB) |
| Logs | `mkdir -p logs` **antes** do `sbatch` | O SLURM abre o arquivo de saída antes de o script rodar |
| `$0` no sbatch | é uma cópia no spool | Submeter da raiz do repositório |
| Contabilidade | `sacct` funciona | Horas de GPU por job: `sacct -j JOB --format=JobID,Elapsed,AllocTRES%60,State` |
| Nó compartilhado | outros jobs no mesmo nó | Tempo por amostra pode variar |
| Sessão de acesso | ~30 min por sessão | Preparar comandos antes; `rsync` numa sessão só |

## Testes de fumaça (do menor ao maior)

Anote a **previsão antes** de cada teste e o resultado depois.

| # | Teste | Comando | Previsão | Resultado |
|---|---|---|---|---|
| 1 | Documentação | npad.ufrn.br: jobs, partições, limites, cotas, scratch | | |
| 2 | GPU e memória | `sinfo -p gpu-4-h200 -o "%P %l %G %N"` e `sinfo -s` | | |
| 3 | Apptainer e imagem | `apptainer --version`; `apptainer pull ~/ollama_0.40.19.sif docker://ollama/ollama:0.40.19` no nó de login | | |
| 4 | Disco | `quota -s` (ou `lfs quota`), `df -h ~ /scratch*`, `du -sh ~/*` | | |
| 5 | Internet no nó de computação | `srun -p gpu-4-h200 --gres=gpu:1 -t 5 curl -sI https://huggingface.co \| head -1` | | |
| 6 | Ollama no nó + Qwen: carga, 1 imagem, determinismo, várias imagens, raciocínio, prompt fixo | `sbatch npad/fumaca.sbatch` → `fumaca_<job>/fumaca.json` e `logs/ollama_<job>.log` (qual runner CUDA ele escolheu?) | | |
| 7 | Lote mínimo + histórico | `EXTRA="--limite 3" SPLIT=dev NOME=fumaca sbatch npad/pipeline.sbatch`; depois `sacct -j JOB` | | |
| 8 | Compilador no nó | `pdflatex --version` dentro de um job (TinyTeX abaixo) | | |

No teste 6, olhar no `fumaca.json`: `segundos_carga` da primeira chamada, `segundos` e `tokens_por_s` de cada caso, `deterministico`, se a resposta de `duas_imagens` cita as **duas** imagens, quantos tokens o raciocínio gasta e se o `prompt_fixo` compila. No log do Ollama: se usou a GPU (e não a CPU) e quanta memória ocupou.

## Preparação (nó de login)

```bash
# 1. código e cliente (Python 3.12 pelo uv; sem torch)
git clone https://github.com/gmourafilho94/ocr_math.git ~/ocr_math && cd ~/ocr_math
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
uv venv -p 3.12 .venv && uv pip install -r requirements.txt

# 2. imagem do Ollama (versão fixada)
apptainer pull ~/ollama_0.40.19.sif docker://ollama/ollama:0.40.19

# 3. pesos (no nó de login: os de computação provavelmente não têm internet)
OLLAMA_MODELS=~/ollama_modelos apptainer exec ~/ollama_0.40.19.sif ollama serve &   # sem GPU, só para baixar
apptainer exec ~/ollama_0.40.19.sif ollama pull qwen3.5:35b-a3b
kill %1

# 4. compilador do validador: TinyTeX na home (~250 MB, sem root)
curl -sL "https://yihui.org/tinytex/install-bin-unix.sh" | sh

# 5. dataset (do computador local; só páginas anonimizadas)
#    rsync -a -e "ssh -p $NPAD_PORT" dataset/ $NPAD_USER@$NPAD_HOST:~/ocr_math/dataset/
```

## Rodando

```bash
cd ~/ocr_math && mkdir -p logs
sbatch npad/fumaca.sbatch
SPLIT=dev NOME=dev_v1_sem_rac sbatch npad/pipeline.sbatch
SPLIT=dev NOME=dev_v1_com_rac RACIOCINIO=1 sbatch npad/pipeline.sbatch
squeue -u $USER;  tail -f logs/ocr-pipeline_<job>.out
```

Trazer os resultados para o computador local:

```bash
rsync -av -e "ssh -p $NPAD_PORT" $NPAD_USER@$NPAD_HOST:~/ocr_math/predicoes ~/repositories/ocr_math/
```
