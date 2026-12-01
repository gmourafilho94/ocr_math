#!/bin/bash
# Sobe o servidor Ollama com a porta aberta (11434). O leitor do projeto é só um cliente HTTP.
#
#   bash servidor/subir_ollama.sh            # Docker, se houver; senão Apptainer (NPAD)
#   MOTOR=apptainer bash servidor/subir_ollama.sh
#
# Versão do Ollama FIXADA: o mesmo modelo em outra versão do runtime pode dar outra saída.
# Ao trocar, registre no CONTEXTO.md (a versão também vai para o meta de cada execução).

VERSAO=${OLLAMA_VERSAO:-0.40.19}
PORTA=${PORTA:-11434}
MODELOS=${OLLAMA_MODELS:-$HOME/ollama_modelos}      # pesos (~22 GB para o q4 do 35b-a3b)
SIF=${SIF:-$HOME/ollama_${VERSAO}.sif}

# determinismo e contexto (o padrão do Ollama corta a conversa em silêncio)
export OLLAMA_NUM_PARALLEL=1               # uma requisição por vez: lotes paralelos mudam a aritmética
export OLLAMA_CONTEXT_LENGTH=${OLLAMA_CONTEXT_LENGTH:-32768}
export OLLAMA_KEEP_ALIVE=${OLLAMA_KEEP_ALIVE:--1}   # não descarrega o modelo entre amostras
export OLLAMA_HOST=0.0.0.0:${PORTA}
mkdir -p "${MODELOS}"

MOTOR=${MOTOR:-$(command -v docker >/dev/null && echo docker || echo apptainer)}
case ${MOTOR} in
  docker)
    docker run -d --rm --gpus all --name ollama -p ${PORTA}:11434 \
      -e OLLAMA_NUM_PARALLEL -e OLLAMA_CONTEXT_LENGTH -e OLLAMA_KEEP_ALIVE \
      -v "${MODELOS}":/root/.ollama/models ollama/ollama:${VERSAO}
    ;;
  apptainer)
    # no NPAD não há Docker (sem root); o Apptainer roda a mesma imagem.
    # Baixar a imagem uma vez, no nó de login:  apptainer pull ${SIF} docker://ollama/ollama:${VERSAO}
    [ -f "${SIF}" ] || { echo "falta ${SIF}: apptainer pull ${SIF} docker://ollama/ollama:${VERSAO}"; exit 1; }
    OLLAMA_MODELS="${MODELOS}" apptainer exec --nv "${SIF}" ollama serve > "${LOG_OLLAMA:-ollama_serve.log}" 2>&1 &
    echo $! > ollama.pid
    ;;
esac

# espera a porta responder
for i in $(seq 1 120); do
  curl -s "http://localhost:${PORTA}/api/version" && echo && exit 0
  sleep 1
done
echo "Ollama não respondeu em 120 s"; exit 1
