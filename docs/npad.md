# NPAD (supercomputador da UFRN)

O que já se sabe (aprendido no projeto [cnn_vs_vit](https://github.com/gmourafilho94/cnn_vs_vit), nov/2026) e os testes de fumaça que faltam para este projeto.

## Como o leitor roda

**Oficial: `transformers` no próprio processo, pesos originais em bf16, PyTorch/CUDA.** O uso fica encapsulado em `leitor.transcrever(imagens)`: prompt fixo + recortes → LaTeX.

Por quê (decisão de 01/12/2026, ver `CONTEXTO.md`):

- **Fidelidade ao modelo:** sem conversão (GGUF) nem quantização; o que se avalia é o Qwen3.5-35B-A3B publicado.
- **Comparabilidade com o Trabalho 2:** o revisor é treinado em PyTorch; leitor e revisor na mesma pilha, e os rascunhos sintéticos de treino saem do mesmo leitor.
- **Métricas da GPU:** memória máxima, tokens de imagem, tokens/s e a **confiança de cada token** (probabilidade do escolhido e da 2ª opção, por um `LogitsProcessor` que só observa). `--salvar-confianca` grava a lista inteira.

Driver: o torch 2.14.1+cu126 roda no driver 560.35 atual (lição do cnn_vs_vit); não é preciso atualizar.

O Ollama (`--backend ollama`, `servidor/subir_ollama.sh`) ficou como experimento opcional, por exemplo para medir o efeito da quantização Q4 no dev. **Não é o leitor avaliado.**

### Disco

Os pesos bf16 ocupam ~72 GB, numa cota de 100 GB na home. Antes de baixar:

1. Descobrir o *scratch* (teste 4) e pôr os pesos lá: `MODELO=/scratch/.../Qwen3.5-35B-A3B`.
2. Ou limpar a home: `du -sh ~/* ~/.cache/*`; apagar o que sobrou do cnn_vs_vit (`geonamebase_prep` ~79 GB, `geobase_dataset` 13,5 GB; há cópia local e no Hugging Face) e `uv cache clean`.

## O que já se sabe do NPAD

| Item | Valor | Consequência aqui |
|---|---|---|
| Partição usada | `gpu-4-h200` (gpunode5: 2× Xeon Gold 6548N, 4× **H200 141 GB**, 700 W). A `gpu-8-h100` estava em manutenção | bf16 (~72 GB) cabe numa placa, com ~65 GB para ativações |
| Limite de tempo | 5 dias por job (gpu-8-h100); conferir a h200 com `sinfo -p gpu-4-h200` | Folgado; as predições são gravadas uma a uma mesmo assim |
| Sistema | RHEL 8, `python3` = 3.6 | Ambiente pelo **uv** com Python 3.12 |
| Instalação | `uv pip install -r requirements-gpu.txt --index-strategy unsafe-best-match` | Sem o `--index-strategy`, o uv para no PyPI e não acha o `+cu126` |
| Cota da home | **100 GB** (flexível) | Pesos bf16 ~72 GB + venv ~6 GB: ver Disco |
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
| 3 | Ambiente | uv + `requirements-gpu.txt`; num job: `python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"` | | |
| 4 | Disco | `quota -s` (ou `lfs quota`), `df -h ~ /scratch*`, `du -sh ~/*` | | |
| 5 | Internet no nó de computação | `srun -p gpu-4-h200 --gres=gpu:1 -t 5 curl -sI https://huggingface.co \| head -1` | | |
| 6 | Qwen: carga, 1 imagem, determinismo, várias imagens, raciocínio, prompt fixo | `sbatch npad/fumaca.sbatch` → `fumaca_<job>/fumaca.json` | | Job 2309403 (02/12, gpunode4): carga 13 s com o cache de páginas do nó (a frio, job 2309210: ~4 min); 65,4 GiB de pesos na GPU, 65,6 máx.; ~25 tokens/s (implementação de referência da atenção linear, sem `flash-linear-attention`); 252 tokens por imagem sintética de 900×300; determinístico; duas imagens citadas; raciocínio 1541 tokens em 59 s contra 17 em 0,7 s; prompt fixo gera `align*` que compila. Pico 180 W, 61% de uso |
| 7 | Pipelines 1 e 2 (nova tentativa) | `sbatch npad/fumaca_pipeline.sbatch`: mini-dataset sintético, pipeline 1 real, rascunhos sabotados (uma `}` a menos), pipeline 2 real → `fumaca_pipeline_<job>/run/resumo.json`. Depois do dataset: `EXTRA="--limite 3" SPLIT=dev NOME=fumaca sbatch npad/pipeline.sbatch` | | Job 2309485 (02/12): p1 3/3 compilam (2–3 s, 35–66 tokens); 2 sabotadas → 1 tentativa extra cada, voltam a compilar com conteúdo idêntico ao p1 (CER 0); a não sabotada fica com 1 tentativa sem chamar o modelo. Achados: o modelo usa `&` apesar da regra 3 e põe `\vec` onde a imagem não tem seta (regra 5 do prompt?) |
| 8 | Compilador no nó | `pdflatex --version` dentro de um job (TinyTeX abaixo) | | OK: o `prompt_fixo` do job 2309403 compilou com `pdflatex` no nó |

No teste 6, olhar no `fumaca.json`: `segundos_carga` e `memoria_pesos_gb` (em `leitor`), `segundos`, `tokens_por_s`, `tokens_imagem` e `memoria_max_gb` de cada caso, `deterministico`, se `duas_imagens` cita as **duas** imagens, quantos tokens o raciocínio gasta, `prob_min` (o token menos confiante) e se o `prompt_fixo` compila.

## Preparação (nó de login)

```bash
# 1. código e ambiente (Python 3.12 pelo uv)
git clone https://github.com/gmourafilho94/ocr_math.git ~/ocr_math && cd ~/ocr_math
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-gpu.txt --index-strategy unsafe-best-match
uv cache clean

# 2. pesos bf16 (no nó de login: os de computação provavelmente não têm internet)
hf download Qwen/Qwen3.5-35B-A3B --local-dir ~/modelos/Qwen3.5-35B-A3B   # ou no scratch: MODELO=...

# 3. compilador do validador: TinyTeX na home (~250 MB, sem root)
curl -sL "https://yihui.org/tinytex/install-bin-unix.sh" | sh

# 4. dataset (do computador local; só páginas anonimizadas)
#    rsync -a -e "ssh -p $NPAD_PORT" dataset/ $NPAD_USER@$NPAD_HOST:~/ocr_math/dataset/
```

Os `.sbatch` carregam `npad/ambiente.sh`: venv, `MODELO`, TinyTeX no `PATH` e `HF_HUB_OFFLINE=1`.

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
