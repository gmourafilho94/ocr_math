# Contexto: diário de decisões e andamento

O desenho do projeto (decidido de 16/11 a 01/12/2026) está em [docs/projeto.md](docs/projeto.md). Aqui ficam as decisões tomadas depois e o estado do trabalho, para retomar numa nova sessão.

## Estilo de trabalho

O usuário quer **aprender**, não só resolver: explicar o conceito antes do comando, pedir previsões antes de rodar (principalmente no NPAD), e ser honesto sobre o que não se sabe.

## 01/12/2026: repositório criado

Decisões de implementação (além do handoff):

- **Scripts planos, em português**, como no cnn_vs_vit. Módulos compartilhados: `comum.py` (manifesto, predições, metadados de execução) e `leitor.py` (backends do Qwen).
- **Decodificação gulosa** (temperatura 0, seed fixa) por padrão (reprodutível); `--amostrar` usa os valores do cartão do modelo. O Qwen3.5 vem com raciocínio **ligado** por padrão no template: aqui o padrão é desligado, e `--raciocinio` liga (hipótese a testar: com raciocínio, sobrecorrige mais).
- **O enunciado não vai para o leitor** por padrão (`--com-enunciado` existe como experimento no dev): saber a resposta certa provavelmente aumenta a sobrecorreção.
- **Pipeline 2 parte do arquivo de predições do pipeline 1**: a primeira tentativa é literalmente a mesma. A conversa da nova tentativa é [foto + prompt] → [resposta anterior] → [erro do compilador + pedido de corrigir só a sintaxe].
- **Gatilho extra opcional** `--gatilhos formato` (sem `align*` ou `[ilegível]` fora de `\text`), para o caso de a falha de compilação ser rara (decisão em aberto nº 2).
- **`erros_aluno`** no manifesto: `{"linha", "escrito", "correto"}` por erro. Com isso a sobrecorreção vira classificável (preservado / sobrecorrigido / outro / linha ausente). Só `linhas_com_erro` dá apenas "linha idêntica ou não".
- **`[ilegível]` e `[figura]` dentro de `\text{}`**, para padronizar (fora dele, compilam no pdflatex, mas como variáveis em itálico; testado em 01/12).
- **Recortes em PNG** (o JPEG original já tem perdas). Ordem padrão (página, y, x), com `ordem_manual` para corrigir.
- **Prompts congelados por sha256** (`prompts/congelados.txt`): os scripts recusam o split `teste` com prompt não congelado.
- **Compilação oficial = pdflatex**; KaTeX como alternativa local rápida. O motor fica gravado no meta de cada execução.
- **Privacidade**: `dataset/`, imagens, predições, relatórios e logs fora do git. O rótulo do piloto não entrou no `docs/projeto.md` público.

Verificado localmente: 15 testes passam (normalizador, validador com KaTeX, avaliação, e ponta a ponta: Label Studio sintético → recortes/manifesto → pipeline 1 e 2 com o leitor simulado → relatório). O caminho pdflatex foi testado depois, com o TeX instalado no WSL (17 testes passam).

## 01/12/2026: leitor via Ollama

Decisão do usuário: o Qwen é usado **como seria usado na prática**, num contêiner com o Ollama e a porta aberta; o uso é simples: **prompt fixo + imagem = LaTeX**. O driver dos nós pode ser atualizado se for preciso.

- `leitor.py` virou um cliente da API nativa do Ollama (`/api/chat`); saíram o backend `transformers`, o `openai` e o `requirements-gpu.txt` (o projeto não depende mais de torch).
- `servidor/subir_ollama.sh`: Ollama 0.40.19 fixado, Docker ou Apptainer (o NPAD não tem Docker), `OLLAMA_NUM_PARALLEL=1`, contexto de 32768 (o padrão corta a conversa em silêncio), modelo sempre carregado.
- Cada execução grava a versão do Ollama, a tag, o **digest** e a quantização do modelo.
- Tag padrão `qwen3.5:35b-a3b` (Q4_K_M, ~22 GB); há `-q8_0` e `-bf16`. **A tag é o modelo avaliado: decidir e não trocar.**
- O pipeline 2 continua multi-turno (prompt fixo + imagem → resposta → erro do compilador → nova resposta): é a única chamada que não é "prompt fixo + imagem".

## 01/12/2026: papel do Trabalho 1
- **O Trabalho 1 é a linha de base do Trabalho 2.** Só o Qwen sozinho e o Qwen com nova tentativa, sem arquitetura nova. O Trabalho 2 responde se a arquitetura com revisor treinado *compensa*: precisa vencer o **pipeline 2** (a alternativa barata), não só o 1, e o ganho é pesado contra o custo (horas de GPU de SFT + GRPO + inferência do revisor).
- Consequências para o Trabalho 2: os rascunhos sintéticos (MathWriting) têm de sair do **mesmo** leitor (mesmos pesos, versões e prompt congelado); hiperparâmetros escolhidos no dev; o teste é o mesmo do Trabalho 1.
- A classificação dos erros do leitor no Trabalho 1 (proporção do tipo 3, "leitura que o texto denuncia") é a estimativa antecipada de quanto o Trabalho 2 pode ganhar.

## 01/12/2026: leitor oficial volta a ser o transformers (bf16)

Revisão da decisão do Ollama, pelo usuário, pensando em fidelidade e em testar a arquitetura:

- O Ollama não só expõe a porta: converte para GGUF, quantiza (Q4_K_M), usa outro motor (llama.cpp), outro template e outro pré-processamento de imagem. Isso muda o modelo avaliado e afasta o leitor da pilha do revisor (PyTorch).
- **Leitor oficial: `transformers`, pesos originais em bf16, PyTorch/CUDA** (torch 2.14.1+cu126 no driver 560 atual). Uso encapsulado em `leitor.transcrever(imagens)`: prompt fixo + recortes → LaTeX.
- Métricas complementares de CUDA em cada predição: tokens de imagem, tempo de pré-processamento, tokens/s, memória máxima, **confiança por token** (prob. do token escolhido e da 2ª opção; média, mínimo, nº de tokens com prob. < 0,5; lista completa com `--salvar-confianca`). A confiança pode ajudar na análise de erros e no Trabalho 2 (onde o leitor hesitou).
- Identidade dos pesos: sha256 do `model.safetensors.index.json` gravado no meta.
- O backend Ollama e `servidor/subir_ollama.sh` ficam como experimento opcional (ex.: efeito da quantização Q4 no dev). Não é o leitor avaliado.
- Volta o problema de **disco**: bf16 ~72 GB numa cota de 100 GB (ver docs/npad.md).
- `LeitorTransformers` ainda **não rodou numa GPU** (sem torch no WSL): o teste de fumaça 6 é o primeiro teste real.

## 01/12/2026: ferramentas locais

- Label Studio 1.23.2 em `~/venvs/anotacao` (uv, Python 3.12, `sentry-sdk<3`); `ferramentas/anotar.sh` sobe em http://localhost:8080.
- `poppler-utils`, `texlive-latex-extra`, `texlive-lang-portuguese`, `latexmk` pelo apt.
- `extrair_paginas.py`: `pdfimages -list` (confere um JPEG por página) + `pdfimages -j`, renomeia para `P04_pag1.jpg`; `--pular-capa`.
- Fluxo das páginas: PDFs e páginas com nome ficam em `~/provas_privadas/` (fora do repositório); só as anonimizadas vão para `dataset/originais/`.

## Estado em 01/12/2026 (noite)

- Local: 20 provas (P01, P03–P21; P02 retirada), 79 páginas extraídas e anonimizadas em `~/provas_privadas/paginas/` (privado). A P01 deu avisos de estrutura no `pdfimages` (conferir as páginas). Chave em `~/provas_privadas/chave.csv` (Pnn ↔ Ann, um aluno por prova). Piloto = P04.
- Falta: copiar para `dataset/originais/`, preencher `dataset/provas.csv` (P04 + 3 no dev), caixas no Label Studio a partir de 02/12.
- NPAD: repositório em `~/ocr_math`, venv recriado em `~/ocr_math/.venv` (o primeiro foi parar em `~/.venv`); download dos pesos bf16 em segundo plano (`setsid nohup`), que ao terminar submete `npad/fumaca.sbatch`. Log em `~/ocr_math/logs/download.log`.

## 02/12/2026: pesos e primeiro teste de fumaça

- `hf download` no nó de login do NPAD abortou com `memory allocation ... failed` (o `hf_xet` paraleliza com buffers grandes e o login limita a memória por usuário). Pesos baixados no WSL em minutos e enviados com rsync. sha256 do `model.safetensors.index.json`: `d8d0b7ca…04205`.
- Job 2309210: a carga dos 72 GB levou ~4 min (~320 MB/s da home); a memória da GPU aparece ocupada antes de os dados chegarem (tensores reservados vazios). Logo após a carga, falhou: o transformers 5 aplica **kernels do Hub** por padrão (`use_kernels=None` → ligado) e tenta baixar `kernels-community/activation`, impossível offline.
- Correção: `use_kernels=False` no `from_pretrained` e `USE_HUB_KERNELS=NO` no `ambiente.sh`. Além de offline, kernels baixados em tempo de execução seriam código fora das versões fixadas. Gravado como `kernels_hub: false` na descrição do leitor.

## 03/12/2026: questões objetivas entram no dataset (decisão em aberto nº 1)

- Muitas provas são objetivas com as contas no verso. Excluí-las encolheria o dataset; são letra real com erros reais. Entram as objetivas **com cálculo atribuível** a uma questão; só com o X, ou contas soltas, ficam fora.
- Enunciado + alternativas = contexto (`pergunta`/`enunciado`); contas = `resposta`. Opção nova `questao_objetiva` no Label Studio, em qualquer caixa da questão → campo derivado no manifesto → subgrupo no `avaliar.py` (objetivas × abertas, porque rascunho é mais bagunçado). Guia v2.
- Pendente de convenção: contas armadas; traço de simplificação (cancelamento) sobre números, visto na P04_Q5c (proposta: transcrever os números e marcar `tem_anotacao_grafica`).
- Prompt (debate de 02/12): em vez de acrescentar regras de borda, a proposta é um `leitor_v2.txt` só com princípios (sem convenções de notação, que ficam com o normalizador), comparado com o v1 no dev.

## Estado em 03/12/2026 (tarde)

- NPAD: testes de fumaça 6, 7 e 8 ok (leitor, pipeline 2 com rascunhos sabotados, pdflatex no nó). Ver docs/npad.md.
- P04 (piloto, dev): caixas prontas (export em `export_p04.json`, fora do git); 10 amostras, 9 transcritas pelo Claude em `dataset/rotulos/` (todas compilam). Amostra cega sorteada: **P04_Q1.3** (versão do Claude em `dataset/pre_anotacao_cega/`, não abrir antes de transcrever do zero). Dúvidas de leitura no `observacoes` do manifesto.
- Convenções novas no guia v2: conta armada, fatoração/divisão, cancelamento, lápis apagado; `conta_complementar` dentro da resposta vira `regioes_internas`.
- `dataset/provas.csv` só com a P04 (matéria em branco). Faltam: matérias e as 3 outras provas do dev.
- Anotação continua em outro computador Linux: cópia de `~/.local/share/label-studio` (tar), Label Studio 1.23.2. O trabalho volta como export JSON.

## 03/12/2026: P04 validada; primeiros jobs reais

- Validação humana da P04: 2 correções em 9 rótulos pré-anotados pelo Claude. Q2: a pré-anotação escreveu 1296 (o certo) onde o aluno escreveu 1290 = **sobrecorreção da própria pré-anotação**. Q1.4: manteve uma raiz que o aluno apagou. Ambas viraram casos de teste (rasura, erro do aluno).
- `prompts/leitor_v2.txt`: só princípios (sem convenções de notação, sem Sarrus, sem a proibição do &; "questão" em vez de "questão aberta"; omite também o apagado). Comparado com o v1 no dev.
- `ferramentas/folha_revisao.py`: PDF de revisão (recorte + rótulo compilado com linhas numeradas).
- NPAD: jobs 2311626 (v1, enviado pelo usuário) e 2311630 (NOME=p04_v2) na fila da gpu-4-h200, P04 sem a Q1.3 rotulada.

## Para retomar (02/12)

1. NPAD: `du -sh ~/modelos/Qwen3.5-35B-A3B` (~72 GB), `tail logs/download.log`, `sacct -X -S today`, ler `fumaca_<job>/fumaca.json`. Se o download parou no logout, repetir o comando (o `hf download` retoma).
2. Previsões anotadas: memória após a carga, segundos por resposta, determinismo.
3. Local: cópia para `dataset/originais/`, `provas.csv`, caixas da P04 → `preparar_dataset.py` → transcrição (Claude) → validação.

## Próximos passos

1. Local: `sudo apt install texlive-latex-extra latexmk` e `python -m pytest -q tests` (testa o caminho pdflatex).
2. NPAD: testes de fumaça 1–8 de [docs/npad.md](docs/npad.md), com previsões. Resolver o **disco** antes de baixar os pesos.
3. Anotação: prova piloto inteira pelo fluxo novo (`preparar_dataset.py`), depois as de desenvolvimento.
4. Dev: medir a taxa de falha de compilação cedo; escolher e congelar o prompt; raciocínio ligado × desligado.

## Decisões em aberto

1. ~~Incluir o rascunho de objetivas~~ (sim, 03/12). Convenções para contas armadas, lápis apagado e cancelamento.
2. Gatilhos extras para a nova tentativa, se a falha de compilação for rara.
3. Confirmar que "RFC" = revisor com SFT.
4. Lista final das equivalências do normalizador (congelar antes da avaliação; `VERSAO_NORMALIZADOR`).
5. Quais alunos ficam no desenvolvimento.
6. Onde ficam os pesos bf16 no NPAD (scratch × home).
