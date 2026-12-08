#!/bin/bash
# Pipelines 1 e 2 em sequência, sobre o mesmo rascunho, numa máquina com GPU.
#
#   MODELO=/caminho/Qwen3.5-35B-A3B SPLIT=dev NOME=dev_v1_sem_rac bash executar/pipeline.sh
#   ... RACIOCINIO=1 ...                       raciocínio ligado
#   ... PROMPT=prompts/leitor_v2.txt ...       outro prompt (só o pipeline 1 recebe; o 2 lê do meta)
#   ... PAPEL=sistema ...                      prompt no turno de sistema (só o pipeline 1 recebe; o 2 lê do meta)
#   ... EXTRA="--max-tokens 32768" ...         opções extras do leitor (as mesmas nos dois pipelines)
#   SPLIT=teste ...                            só com prompt congelado (prompts/congelados.txt)
#
# Saída: predicoes/<NOME>_p1/ e predicoes/<NOME>_p2/ (predicoes.jsonl, meta_*.json, gpu_*.csv).
# As predições são gravadas uma a uma: se a execução for interrompida, rode de novo e as amostras
# feitas são puladas. Num agendador de jobs (SLURM etc.), basta chamar este script de dentro do job;
# o meta de cada execução registra as variáveis SLURM_* se existirem.
#
# Avaliação (em qualquer máquina):
#   python avaliar.py --split $SPLIT --pred p1=predicoes/<NOME>_p1 --pred p2=predicoes/<NOME>_p2 --saida relatorios/<NOME>

set -euo pipefail
cd "$(dirname "$0")/.."

MODELO=${MODELO:?defina MODELO (pasta dos pesos bf16 ou id do Hugging Face)}
SPLIT=${SPLIT:?defina SPLIT=dev ou SPLIT=teste}
NOME=${NOME:?defina NOME}
PROMPT=${PROMPT:-prompts/leitor_v1.txt}
PAPEL=${PAPEL:-usuario}
EXTRA=${EXTRA:-}
[ -n "${RACIOCINIO:-}" ] && EXTRA="${EXTRA} --raciocinio"
P1=predicoes/${NOME}_p1
P2=predicoes/${NOME}_p2
[ -s dataset/manifesto.jsonl ] || {
    echo "Dataset ausente ou vazio (dataset/manifesto.jsonl). Baixe-o e extraia em dataset/: ver dataset/README.md, seção \"Obter o dataset\"." >&2
    exit 1
}
mkdir -p "${P1}" "${P2}"

if command -v nvidia-smi >/dev/null; then  # uso da GPU a cada 5 s, para as horas de GPU e a memória
    nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,power.draw,temperature.gpu \
               --format=csv -l 5 > "${P1}/gpu_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}.csv" &
    trap 'kill $(jobs -p) 2>/dev/null' EXIT
fi

python gerar_rascunhos.py --split "${SPLIT}" --saida "${P1}" --modelo "${MODELO}" --prompt "${PROMPT}" --papel-prompt "${PAPEL}" ${EXTRA}
python loop_validador.py  --split "${SPLIT}" --rascunhos "${P1}" --saida "${P2}" --modelo "${MODELO}" ${EXTRA}
