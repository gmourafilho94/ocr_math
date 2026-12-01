#!/bin/bash
# Sobe o Label Studio (venv ~/venvs/anotacao, Python 3.12) em http://localhost:8080
# No primeiro uso: crie a conta local, crie o projeto e cole ferramentas/label_studio.xml
# em Settings > Labeling Interface > Code.
source ~/venvs/anotacao/bin/activate
exec label-studio start --port ${PORTA:-8080} --no-browser
