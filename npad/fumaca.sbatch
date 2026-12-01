#!/bin/bash
#SBATCH --job-name=ocr-fumaca
#SBATCH --partition=gpu-4-h200       # H200 141 GB: o Qwen3.5-35B-A3B em bf16 (~72 GB) cabe numa placa
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G                    # carga dos pesos passa pela RAM do nó
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#
# Teste de fumaça do leitor: carga, memória, tempo por resposta, várias imagens no prompt,
# raciocínio ligado x desligado. Ver docs/npad.md (item 6): anote a PREVISÃO antes de submeter.
#
# Uso (no nó de login, na raiz do repositório):
#   mkdir -p logs && sbatch npad/fumaca.sbatch
#   IMAGENS="dataset/recortes/P04_Q5a_1.png" sbatch npad/fumaca.sbatch    # com um recorte real
#
# Não use "cd $(dirname $0)": no sbatch o $0 é uma cópia no spool. O job roda no diretório
# de onde foi submetido (SLURM_SUBMIT_DIR).

source npad/ambiente.sh             # caminho relativo à raiz do repositório (de onde se submete)

SAIDA=fumaca_${SLURM_JOB_ID:-local}
mkdir -p ${SAIDA}
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,power.draw,temperature.gpu \
           --format=csv -l 1 > ${SAIDA}/gpu.csv &
trap 'kill $(jobs -p) 2>/dev/null' EXIT

python fumaca_qwen.py --modelo ${MODELO} --saida ${SAIDA}/fumaca.json ${IMAGENS:+--imagens ${IMAGENS}}
