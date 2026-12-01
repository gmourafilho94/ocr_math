# Carregado pelos .sbatch: ambiente Python, caminho do modelo e modo offline.
# Valores podem ser trocados por variável de ambiente antes do sbatch.

VENV=${VENV:-$HOME/ocr_math/.venv}
MODELO=${MODELO:-$HOME/modelos/Qwen3.5-35B-A3B}     # ver docs/npad.md: cota da home x scratch
[ -f "${VENV}/bin/activate" ] && source "${VENV}/bin/activate"

# TinyTeX instalado na home (pdflatex do validador); ver docs/npad.md
[ -d "$HOME/.TinyTeX/bin" ] && export PATH="$(ls -d $HOME/.TinyTeX/bin/*/ | head -1):$PATH"

# nós de computação provavelmente sem internet: tudo baixado antes, no nó de login
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export PYTHONUNBUFFERED=1

echo "=== $(date) | $(hostname) | job ${SLURM_JOB_ID:-local} | modelo ${MODELO}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null
