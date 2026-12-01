# NPAD (supercomputador da UFRN)

O que já se sabe (aprendido no projeto [cnn_vs_vit](https://github.com/gmourafilho94/cnn_vs_vit), nov/2026) e os testes de fumaça que faltam para este projeto.

## O que já se sabe

| Item | Valor | Consequência aqui |
|---|---|---|
| Partição usada | `gpu-4-h200` (gpunode5: 2× Xeon Gold 6548N, 4× **H200 141 GB**, 700 W). A `gpu-8-h100` estava em manutenção | O Qwen3.5-35B-A3B em bf16 (~72 GB de pesos) cabe numa H200 só |
| Limite de tempo | 5 dias por job (gpu-8-h100); conferir a h200 com `sinfo -p gpu-4-h200` | Folgado; as predições são gravadas uma a uma mesmo assim |
| Sistema | RHEL 8, `python3` = 3.6 | Ambiente pelo **uv** com Python 3.12 |
| Driver NVIDIA | 560.35.03 → CUDA até **12.6** | `torch==2.14.1+cu126` (o mais novo para cu126). Ver vLLM abaixo |
| Instalação | `uv pip install -r requirements-gpu.txt --index-strategy unsafe-best-match` | Sem o `--index-strategy`, o uv para no PyPI e não acha o `+cu126` |
| Cota da home | **100 GB** (flexível) | Pesos bf16 ~72 GB + venv ~6 GB + cache do uv. **Ver disco abaixo** |
| Logs | `mkdir -p logs` **antes** do `sbatch` | O SLURM abre o arquivo de saída antes de o script rodar |
| `$0` no sbatch | é uma cópia no spool | Não usar `cd $(dirname $0)`: submeter da raiz do repositório |
| Contabilidade | `sacct` funciona (`ConsumedEnergyRaw` é do nó inteiro) | Horas de GPU por job: `sacct -j JOB --format=JobID,Elapsed,AllocTRES%60,State` |
| Nó compartilhado | outros jobs no mesmo nó | Tempo por amostra pode variar; registrar o nó e o `squeue` se for comparar latência |
| Sessão de acesso | ~30 min por sessão | Preparar comandos antes; `rsync` numa sessão só |

### vLLM × transformers

O `vllm` 0.34 (atual) fixa `torch==2.14.0` do PyPI, compilado para um CUDA mais novo que o 12.6 do driver. Por isso o backend padrão é o **`transformers` no próprio processo** (`--backend transformers`), que roda com o torch cu126. Para ~100 amostras é suficiente.

Se a latência incomodar, testar o vLLM num venv separado (`--backend openai --url http://localhost:8000/v1`, com `vllm serve` no mesmo job). Previsão a anotar antes: o import do vLLM falha com erro de versão de CUDA/driver?

### Disco

Os pesos bf16 (~72 GB) não cabem com folga na cota de 100 GB, ainda mais se sobrar algo do `cnn_vs_vit` (o `.npy` de 79 GB e o dataset de 13,5 GB). Opções, em ordem:

1. Descobrir o *scratch* (item 4 abaixo) e pôr os pesos lá: `MODELO=/scratch/.../Qwen3.5-35B-A3B`.
2. Limpar a home: `du -sh ~/* ~/.cache/*`; apagar o `geonamebase_prep`/`geobase_dataset` do cnn_vs_vit (há cópia local e no Hugging Face) e `uv cache clean`.
3. Usar `Qwen/Qwen3.5-35B-A3B-FP8` (~37 GB). Muda o modelo avaliado: só como último recurso, e registrar.

## Testes de fumaça (do menor ao maior)

Anote a **previsão antes** de cada teste e o resultado depois.

| # | Teste | Comando | Previsão | Resultado |
|---|---|---|---|---|
| 1 | Documentação | npad.ufrn.br: jobs, partições, limites, cotas, scratch | | |
| 2 | GPU e memória | `sinfo -p gpu-4-h200 -o "%P %l %G %N"` e `sinfo -s` | | |
| 3 | Ambiente | uv + `requirements-gpu.txt`; `python -c "import torch, transformers; print(torch.cuda.is_available())"` num job interativo | | |
| 4 | Disco | `quota -s` (ou `lfs quota`), `df -h ~ /scratch*`, `du -sh ~/*` | | |
| 5 | Internet no nó de computação | `srun -p gpu-4-h200 --gres=gpu:1 -t 5 curl -sI https://huggingface.co \| head -1` | | |
| 6 | Qwen: carga, 1 imagem, várias imagens, raciocínio | `sbatch npad/fumaca.sbatch` → `fumaca_<job>/fumaca.json` | | |
| 7 | Lote mínimo + histórico | `EXTRA="--limite 3" SPLIT=dev NOME=fumaca sbatch npad/pipeline.sbatch`; depois `sacct -j JOB` | | |
| 8 | Compilador no nó | `pdflatex --version` dentro de um job (TinyTeX abaixo) | | |

No teste 6, olhar no `fumaca.json`: `carga_s`, `memoria_apos_carga_gb`, `segundos` e `tokens_por_s` de cada caso, se a resposta de `duas_imagens` cita as **duas** imagens, e quantos tokens o modo de raciocínio gasta.

## Preparação (nó de login)

```bash
# 1. código
git clone https://github.com/gmourafilho94/ocr_math.git ~/ocr_math && cd ~/ocr_math

# 2. ambiente (Python 3.12 pelo uv)
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-gpu.txt --index-strategy unsafe-best-match
uv cache clean

# 3. pesos (no nó de login: os de computação provavelmente não têm internet)
hf download Qwen/Qwen3.5-35B-A3B --local-dir ~/modelos/Qwen3.5-35B-A3B   # ou no scratch: MODELO=...

# 4. compilador do validador: TinyTeX na home (~250 MB, sem root)
curl -sL "https://yihui.org/tinytex/install-bin-unix.sh" | sh
~/.TinyTeX/bin/*/tlmgr install amsmath amsfonts   # se o validador acusar pacote faltando

# 5. dataset (do computador local; só páginas anonimizadas)
#    rsync -a -e "ssh -p $NPAD_PORT" dataset/ $NPAD_USER@$NPAD_HOST:~/ocr_math/dataset/
```

Os `.sbatch` carregam `npad/ambiente.sh`: venv, caminho do modelo (`MODELO`), TinyTeX no `PATH` e `HF_HUB_OFFLINE=1`.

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
