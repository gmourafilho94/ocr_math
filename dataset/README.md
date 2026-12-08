# dataset/ (privado)

Nada aqui é versionado além deste README e de `provas.exemplo.csv`: são provas reais de alunos.
O uso está autorizado no âmbito da disciplina de Deep Learning.

## Obter o dataset

O dataset pronto (recortes, rótulos e manifesto) fica numa pasta do Google Drive com acesso sob
pedido: **LINK A DEFINIR**. Baixe e extraia aqui, de modo que fique:

```
dataset/manifesto.jsonl
dataset/recortes/...
dataset/rotulos/...
```

Os scripts (`gerar_rascunhos.py`, `loop_validador.py`, `avaliar.py`, `executar/pipeline.sh`) param
com uma mensagem se o manifesto não existir, estiver vazio ou citar recortes e rótulos que faltam.

```
dataset/
├── originais/        páginas inteiras ANONIMIZADAS (retângulo preto sólido, imagem achatada), P04_pag3.jpg
├── recortes/         só as respostas: <amostra>_<k>.png, em ordem de leitura (gerado)
├── contexto/         recortes de enunciado e pergunta, para transcrever o texto (gerado)
├── rotulos/          um .tex por amostra; todo rótulo compila
├── provas.csv        prova_id,aluno_id,materia,split   (copie de provas.exemplo.csv)
└── manifesto.jsonl   uma linha por item (gerado por preparar_dataset.py; ver docs/guia_anotacao.md)
```

- A chave nome → `aluno_id` fica **fora** do repositório, em arquivo protegido.
- `split` é **por aluno**: ~4 provas `dev` (escolha de prompt e checagens), ~16 `teste` (só na avaliação final).
- Extração das páginas dos PDFs sem recompressão: `pdfimages -list prova.pdf` e depois `pdfimages -j prova.pdf P04`
  (numera a partir de 000; renomeie para `P04_pag1.jpg`… conferindo visualmente).
- Para levar à máquina da GPU: `rsync -a dataset/ USUARIO@HOST:~/ocr_math/dataset/` (o dataset nunca vai para o repositório).
