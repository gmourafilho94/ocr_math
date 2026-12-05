#!/bin/bash
# Rodada de desenvolvimento: as quatro condições (prompt v1/v2 × raciocínio), uma depois da outra,
# no MESMO modelo de GPU e com o MESMO limite de tokens (a decodificação gulosa só é reprodutível
# na mesma placa).
#
#   MODELO=/caminho/Qwen3.5-35B-A3B bash executar/rodada_dev.sh
#   MODELO=... MAX_TOKENS=65536 PREFIXO=dev_qwen4 bash executar/rodada_dev.sh
#
# Custo não entra na avaliação: o limite é alto para não cortar o modelo. Raciocínio que não
# termina dentro do limite fica registrado como "sem resposta" (raciocinio_incompleto).
#
# Depois:
#   for c in v1_sem_rac v2_sem_rac v1_com_rac v2_com_rac; do
#     python avaliar.py --split dev --pred p1=predicoes/${PREFIXO}_${c}_p1 --pred p2=predicoes/${PREFIXO}_${c}_p2 \
#       --saida relatorios/${PREFIXO}_${c}
#   done

set -euo pipefail
cd "$(dirname "$0")/.."
MAX_TOKENS=${MAX_TOKENS:-32768}
PREFIXO=${PREFIXO:-dev}

for prompt in v1 v2; do
    for rac in sem com; do
        r=""; [ $rac = com ] && r=1
        SPLIT=dev NOME=${PREFIXO}_${prompt}_${rac}_rac PROMPT=prompts/leitor_${prompt}.txt RACIOCINIO=$r \
            EXTRA="--max-tokens ${MAX_TOKENS}" bash executar/pipeline.sh
    done
done
