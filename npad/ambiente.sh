# Carregado pelos .sbatch: cliente (venv), compilador do validador e servidor Ollama.
# Valores podem ser trocados por variável de ambiente antes do sbatch.

VENV=${VENV:-$HOME/ocr_math/.venv}
[ -f "${VENV}/bin/activate" ] && source "${VENV}/bin/activate"

# TinyTeX na home (pdflatex do validador); ver docs/npad.md
[ -d "$HOME/.TinyTeX/bin" ] && export PATH="$(ls -d $HOME/.TinyTeX/bin/*/ | head -1):$PATH"
export PYTHONUNBUFFERED=1

echo "=== $(date) | $(hostname) | job ${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null

# Servidor: se OLLAMA_URL já aponta para um servidor (outro nó, outra máquina), usa ele.
# Senão, sobe o Ollama neste job e derruba no fim.
if [ -z "${OLLAMA_URL:-}" ]; then
    export LOG_OLLAMA=logs/ollama_${SLURM_JOB_ID:-local}.log
    MOTOR=apptainer bash servidor/subir_ollama.sh || exit 1
    trap 'kill $(cat ollama.pid) 2>/dev/null; kill $(jobs -p) 2>/dev/null' EXIT
    export OLLAMA_URL=http://localhost:11434
fi
echo "leitor: ${OLLAMA_URL}"
