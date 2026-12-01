#!/bin/bash
#SBATCH --job-name=ocr-fumaca
#SBATCH --partition=gpu-4-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#
# Teste de fumaça do leitor: sobe o Ollama no nó, roda fumaca_qwen.py, derruba.
# Anote a PREVISÃO antes de submeter (docs/npad.md, item 6).
#
#   mkdir -p logs && sbatch npad/fumaca.sbatch
#   IMAGENS="dataset/recortes/P04_Q5a_1.png" sbatch npad/fumaca.sbatch    # com um recorte real
#
# Submeter da raiz do repositório (no sbatch o $0 é uma cópia no spool).

source npad/ambiente.sh

SAIDA=fumaca_${SLURM_JOB_ID:-local}
mkdir -p ${SAIDA}
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,power.draw,temperature.gpu \
           --format=csv -l 1 > ${SAIDA}/gpu.csv &

python fumaca_qwen.py --url ${OLLAMA_URL} --saida ${SAIDA}/fumaca.json ${IMAGENS:+--imagens ${IMAGENS}}
