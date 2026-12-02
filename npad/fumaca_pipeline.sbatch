#!/bin/bash
#SBATCH --job-name=ocr-fumaca-pipeline
#SBATCH --partition=gpu-4-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#
# Teste de fumaça dos pipelines 1 e 2 com mini-dataset sintético e rascunhos sabotados
# (ver fumaca_pipeline.py). Anote a PREVISÃO antes de submeter (docs/npad.md, item 7).
#
#   mkdir -p logs && sbatch npad/fumaca_pipeline.sbatch
#   RACIOCINIO=1 sbatch npad/fumaca_pipeline.sbatch
#
# Submeter da raiz do repositório.

source npad/ambiente.sh

SAIDA=fumaca_pipeline_${SLURM_JOB_ID:-local}
mkdir -p ${SAIDA}
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,power.draw,temperature.gpu \
           --format=csv -l 1 > ${SAIDA}/gpu.csv &

python fumaca_pipeline.py --saida ${SAIDA}/run --modelo ${MODELO} ${RACIOCINIO:+--raciocinio}
