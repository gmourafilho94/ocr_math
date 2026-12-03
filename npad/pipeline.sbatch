#!/bin/bash
#SBATCH --job-name=ocr-pipeline
#SBATCH --partition=gpu-4-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G                    # a carga dos pesos passa pela RAM do nó
#SBATCH --time=06:00:00              # as predições são gravadas uma a uma: se o tempo acabar, submeta de novo
#SBATCH --output=logs/%x_%j.out
#
# Pipelines 1 e 2 em sequência, sobre o mesmo rascunho.
#
#   SPLIT=dev  NOME=dev_v1_sem_rac              sbatch npad/pipeline.sbatch
#   SPLIT=dev  NOME=dev_v1_com_rac RACIOCINIO=1 sbatch npad/pipeline.sbatch
#   SPLIT=dev  NOME=dev_v2_sem_rac PROMPT=prompts/leitor_v2.txt sbatch npad/pipeline.sbatch
#   SPLIT=teste NOME=teste_v1 sbatch npad/pipeline.sbatch     (só com o prompt congelado)
#
# Saída: predicoes/<NOME>_p1/ e predicoes/<NOME>_p2/ (predicoes.jsonl, meta_*.json, gpu.csv)
# Depois, no nó de login ou localmente:
#   python avaliar.py --split $SPLIT --pred p1=predicoes/<NOME>_p1 --pred p2=predicoes/<NOME>_p2 --saida relatorios/<NOME>
# Horas de GPU do job: sacct -j <job> --format=JobID,Elapsed,AllocTRES%60,State

source npad/ambiente.sh

SPLIT=${SPLIT:?defina SPLIT=dev ou SPLIT=teste}
NOME=${NOME:?defina NOME}
EXTRA=${EXTRA:-}                                   # ex.: "--limite 5" ou "--salvar-confianca"
PROMPT=${PROMPT:-prompts/leitor_v1.txt}            # só o pipeline 1 recebe: o 2 lê do meta do rascunho
[ -n "${RACIOCINIO:-}" ] && EXTRA="${EXTRA} --raciocinio"
P1=predicoes/${NOME}_p1
P2=predicoes/${NOME}_p2
mkdir -p ${P1} ${P2}

nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,power.draw,temperature.gpu \
           --format=csv -l 5 > ${P1}/gpu_${SLURM_JOB_ID:-local}.csv &

python gerar_rascunhos.py --split ${SPLIT} --saida ${P1} --modelo ${MODELO} --prompt ${PROMPT} ${EXTRA} || exit 1
python loop_validador.py  --split ${SPLIT} --rascunhos ${P1} --saida ${P2} --modelo ${MODELO} ${EXTRA}
