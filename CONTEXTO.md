# Contexto: diário de decisões e andamento

O desenho do projeto (decidido de 16/11 a 01/12/2026) está em [docs/projeto.md](docs/projeto.md). Aqui ficam as decisões tomadas depois e o estado do trabalho, para retomar numa nova sessão.

## Estilo de trabalho

O usuário quer **aprender**, não só resolver: explicar o conceito antes do comando, pedir previsões antes de rodar (principalmente no NPAD), e ser honesto sobre o que não se sabe.

## 01/12/2026: repositório criado

Decisões de implementação (além do handoff):

- **Scripts planos, em português**, como no cnn_vs_vit. Módulos compartilhados: `comum.py` (manifesto, predições, metadados de execução) e `leitor.py` (backends do Qwen).
- **Backend padrão `transformers`** no próprio processo. O vLLM 0.34 fixa `torch==2.14.0` do PyPI, e o driver dos nós (560.35) só vai até CUDA 12.6 (lição do cnn_vs_vit). `requirements-gpu.txt` resolve para torch 2.14.1+cu126, torchvision 0.29.1+cu126, transformers 5.25.0 (que tem `Qwen3_5MoeForConditionalGeneration`). **Não testado numa GPU ainda.**
- **Decodificação gulosa** por padrão (reprodutível); `--amostrar` usa os valores do cartão do modelo. O Qwen3.5 vem com raciocínio **ligado** por padrão no template: aqui o padrão é desligado, e `--raciocinio` liga (hipótese a testar: com raciocínio, sobrecorrige mais).
- **O enunciado não vai para o leitor** por padrão (`--com-enunciado` existe como experimento no dev): saber a resposta certa provavelmente aumenta a sobrecorreção.
- **Pipeline 2 parte do arquivo de predições do pipeline 1**: a primeira tentativa é literalmente a mesma. A conversa da nova tentativa é [foto + prompt] → [resposta anterior] → [erro do compilador + pedido de corrigir só a sintaxe].
- **Gatilho extra opcional** `--gatilhos formato` (sem `align*` ou `[ilegível]` fora de `\text`), para o caso de a falha de compilação ser rara (decisão em aberto nº 2).
- **`erros_aluno`** no manifesto: `{"linha", "escrito", "correto"}` por erro. Com isso a sobrecorreção vira classificável (preservado / sobrecorrigido / outro / linha ausente). Só `linhas_com_erro` dá apenas "linha idêntica ou não".
- **`[ilegível]` e `[figura]` dentro de `\text{}`**: fora dele, o `í` em modo matemático não compila no pdflatex.
- **Recortes em PNG** (o JPEG original já tem perdas). Ordem padrão (página, y, x), com `ordem_manual` para corrigir.
- **Prompts congelados por sha256** (`prompts/congelados.txt`): os scripts recusam o split `teste` com prompt não congelado.
- **Compilação oficial = pdflatex**; KaTeX como alternativa local rápida. O motor fica gravado no meta de cada execução.
- **Privacidade**: `dataset/`, imagens, predições, relatórios e logs fora do git. O rótulo do piloto não entrou no `docs/projeto.md` público.

Verificado localmente: 15 testes passam (normalizador, validador com KaTeX, avaliação, e ponta a ponta: Label Studio sintético → recortes/manifesto → pipeline 1 e 2 com o leitor simulado → relatório). O caminho pdflatex do validador **não foi testado** (sem TeX instalado no WSL).

## Próximos passos

1. Local: `sudo apt install texlive-latex-extra latexmk` e `python -m pytest -q tests` (testa o caminho pdflatex).
2. NPAD: testes de fumaça 1–8 de [docs/npad.md](docs/npad.md), com previsões. Resolver o **disco** antes de baixar os pesos.
3. Anotação: prova piloto inteira pelo fluxo novo (`preparar_dataset.py`), depois as de desenvolvimento.
4. Dev: medir a taxa de falha de compilação cedo; escolher e congelar o prompt; raciocínio ligado × desligado.

## Decisões em aberto

1. Incluir ou não o rascunho de questões objetivas (e convenções para contas armadas e lápis apagado).
2. Gatilhos extras para a nova tentativa, se a falha de compilação for rara.
3. Confirmar que "RFC" = revisor com SFT.
4. Lista final das equivalências do normalizador (congelar antes da avaliação; `VERSAO_NORMALIZADOR`).
5. Quais alunos ficam no desenvolvimento.
6. Onde ficam os pesos no NPAD (scratch × home × FP8).
