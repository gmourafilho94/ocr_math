# Carregado pelos .sbatch: ambiente Python, pesos do leitor e modo offline.
# Valores podem ser trocados por variável de ambiente antes do sbatch.

VENV=${VENV:-$HOME/ocr_math/.venv}
export MODELO=${MODELO:-$HOME/modelos/Qwen3.5-35B-A3B}   # pesos bf16 (~72 GB): ver "Disco" em docs/npad.md
[ -f "${VENV}/bin/activate" ] && source "${VENV}/bin/activate"

# TinyTeX na home (pdflatex do validador); ver docs/npad.md
[ -d "$HOME/.TinyTeX/bin" ] && export PATH="$(ls -d $HOME/.TinyTeX/bin/*/ | head -1):$PATH"

# nós de computação provavelmente sem internet: tudo baixado antes, no nó de login
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=NO          # transformers 5: não baixar kernels do Hub (offline e fora das versões fixadas)
export PYTHONUNBUFFERED=1

echo "=== $(date) | $(hostname) | job ${SLURM_JOB_ID:-local} | modelo ${MODELO}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null
trap 'kill $(jobs -p) 2>/dev/null' EXIT    # coletores em segundo plano não ficam órfãos
