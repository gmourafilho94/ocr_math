# OCR de respostas manuscritas de matemática para LaTeX

Este projeto transforma a foto de uma resolução de matemática feita à mão por um aluno em **LaTeX** (a linguagem em que se escrevem fórmulas matemáticas), e mede o quanto essa transcrição é **fiel ao que o aluno escreveu, inclusive aos erros dele**.

Por que a fidelidade aos erros importa: num sistema que ajuda o professor a corrigir provas, a transcrição precisa mostrar o que está na folha. Os modelos de visão e linguagem (VLMs, modelos que leem imagens e escrevem texto) mais fortes tendem a "consertar" sem avisar o erro do aluno: onde ele escreveu 36 × 36 = 1290, o modelo escreve 1296. O resultado parece melhor, mas apaga justamente o que o professor precisava ver. Esse problema se chama **sobrecorreção**, e é o que diferencia este trabalho de um teste comum de OCR (ver *When VLMs 'Fix' Students*, arXiv:2604.22774).

Projeto da disciplina de Deep Learning da UFRN. O desenho completo está em [docs/projeto.md](docs/projeto.md).

## Pergunta de pesquisa

*O quanto um VLM pronto, sem treino adicional, transcreve com fidelidade respostas manuscritas de matemática? E uma nova tentativa guiada por um validador melhora essa fidelidade sem aumentar a sobrecorreção?*

## Resultados

Conjunto de teste: **129 itens de questão de 16 provas reais** (um aluno por prova), com **210 erros do aluno** anotados. Três leitores, todos com o mesmo prompt, congelado antes de abrir o teste.

| Leitor (pipeline 1) | CER ↓ | Erros preservados ↑ | Sobrecorreção ↓ | Compila (p1 → p2) | Idêntico ao rótulo |
|---|---|---|---|---|---|
| Qwen3.5-9B | 29,3% [23,4; 35,6] | 70,0% | 0,5% | 92,2% → 93,0% | 3,1% |
| **Qwen4-35B-A3B** | **25,8%** [20,4; 31,1] | **71,4%** | 1,4% | 94,6% → 97,7% | 2,3% |
| Qwen3.5-35B-A3B | 32,0% [25,0; 39,2] | 63,8% | 2,9% | 97,7% → 99,2% | 1,6% |

Entre colchetes, o intervalo de confiança de 95% por *bootstrap* por prova (as amostras de um mesmo aluno são reamostradas juntas, B = 10.000). As métricas estão explicadas em [Métricas](#métricas).

**O que os números dizem**

1. **A leitura ainda erra bastante.** De 26% a 32% dos tokens saem diferentes do rótulo, e quase nenhuma resposta sai idêntica: as resoluções são longas, e um único símbolo errado já basta. O Qwen4-35B-A3B é o melhor leitor, e a diferença dele para o Qwen3.5-35B-A3B (−6,1 pontos de CER, IC95% [−10,8; −1,5]) é a **única diferença entre modelos que se sustenta estatisticamente**. Com 16 alunos, os outros intervalos se sobrepõem.
2. **A sobrecorreção é rara, mas tem um padrão.** Fica entre 0,5% e 2,9% dos erros do aluno. O que não é preservado é, quase sempre, erro de leitura, não correção. Mas o modelo maior (Qwen3.5-35B-A3B) é o único que corrige **erros de conceito e erros propagados** (por exemplo, trocar o volume 1/6 pelo 1/3 correto), justamente o tipo de erro que o professor mais precisa ver.
3. **A nova tentativa (pipeline 2) é segura e barata, mas só ajuda a compilar.** Devolver ao modelo a mensagem de erro do compilador aumenta a taxa de compilação e deixa o CER, a preservação e a sobrecorreção iguais: corrigir a sintaxe não faz o modelo "consertar" a matemática, mas também não melhora a leitura.

**Ablação do prompt.** O prompt v1 foi desmontado numa escada de versões, cada uma contida na seguinte e usando só frases do próprio v1: **A0** (só a tarefa e o formato da resposta) ⊂ **A1** (+ fidelidade ao aluno) ⊂ **A2** (+ ordem de leitura e o ambiente `align*`) ⊂ **v1** (+ convenções de notação). Também se testou o v1 no turno de sistema (**S**). Todos os degraus foram rodados no teste completo, nos três modelos, e **todos são reportados; nenhum foi escolhido depois de ver os números**.

| Compila (p1) | A0 | A1 | A2 | v1 | S |
|---|---|---|---|---|---|
| Qwen3.5-9B | 73,6% | 52,7% | 90,7% | 92,2% | 94,6% |
| Qwen4-35B-A3B | 11,6% | 11,6% | 88,4% | 94,6% | 94,6% |
| Qwen3.5-35B-A3B | 75,2% | 69,0% | 95,3% | 97,7% | 81,4% |

- **O prompt vale mais pelo formato do que pelas regras.** A frase que entra no A2 (ordem de leitura + `align*`) é a que estabiliza a saída: sem ela, os modelos escrevem fórmulas fora de qualquer ambiente matemático (o Qwen4 compila só 11,6%) ou, no 9B, entram em laço até o limite de tokens. O CER fica parecido entre os degraus, exceto nos laços.
- A previsão registrada antes de rodar ("A1 será melhor que A2, porque com mais regras o modelo se perde") **não se confirmou**.
- Decisões de relato: o CER é reportado **como encontrado**, inclusive acima de 100% quando uma resposta entra em laço (no 9B A0, A1 e S); a compilação é reportada **como está**, com o dado comparativo "se as linhas estivessem delimitadas" só como nota (`ferramentas/compilar_com_delimitador.py`).

**Limitações.** São 16 alunos no teste, então só diferenças grandes aparecem. O teste é mais difícil que o desenvolvimento (CER de 4 a 9 pontos maior). E parte do que a métrica de sobrecorreção classifica como "outro" é diferença de notação (`-4\hat{\imath}` onde o aluno escreveu `-4i`), não erro de leitura: uma régua tolerante à notação, usada só como análise de sensibilidade, recupera cerca de 7 pontos de preservação em cada modelo, sem mudar a ordem entre eles.

Os relatórios completos (por amostra, por subgrupo, McNemar, bootstrap) ficam em `relatorios/`, fora do repositório porque citam trechos das provas.

## Metodologia

### O caminho de uma resposta

```
Foto ──► recorte da resposta ──► LEITOR (VLM congelado) ──► LaTeX final
                                      ▲                            │
                                      └── erro do compilador ◄─────┘  VALIDADOR (código, sem IA)
                                          (pipeline 2)
```

- **Leitor**: um VLM pronto, sem treino. Três foram comparados: Qwen3.5-9B (denso), Qwen3.5-35B-A3B e Qwen4-35B-A3B (ambos *mixture of experts*, com ~3B de parâmetros ativos por token). Todos rodam com `transformers`, **pesos originais em bf16** (sem conversão nem quantização), decodificação gulosa (determinística), raciocínio desligado e limite de 32.768 tokens. O uso fica encapsulado em `leitor.transcrever(imagens)`: **prompt fixo + recortes → LaTeX**. Cada execução grava a identidade dos pesos, as versões das bibliotecas, a memória da GPU e a confiança de cada token gerado.
- **Validador**: código comum, sem IA. Compila o LaTeX (pdflatex ou KaTeX) e devolve a mensagem de erro; também calcula as métricas de fidelidade.
- **O enunciado não vai para o leitor**: saber a resposta certa provavelmente aumentaria a sobrecorreção.

| Pipeline | O que muda | Treino |
|---|---|---|
| 1. Leitor sozinho | a foto vira o rascunho, que é a saída final | não |
| 2. Leitor + nova tentativa | se o rascunho não compilar, a mensagem de erro volta ao leitor com a foto (até 3 tentativas no total) | não |

Cada pipeline muda **uma única coisa** em relação ao anterior, e todos partem do **mesmo rascunho** do leitor: o pipeline 2 lê o arquivo de predições do pipeline 1, e a primeira tentativa é literalmente a mesma.

### Dataset

**20 provas reais** de álgebra vetorial e matemática básica, uma por aluno, com uso autorizado no âmbito da disciplina. As páginas foram **anonimizadas** antes de qualquer outro passo (retângulo preto sólido sobre nome e matrícula, imagem achatada), e a chave nome → aluno fica fora do repositório.

- **164 itens de questão** (cada item é uma resposta, que pode ocupar mais de um recorte), separados **por aluno**: 4 provas de desenvolvimento (35 itens), usadas para escolher e congelar o prompt, e 16 provas de teste (129 itens), avaliadas só depois de os rótulos estarem fechados.
- **Disciplina do teste**: o prompt é escolhido no desenvolvimento e congelado (`sha256sum prompts/leitor_vN.txt >> prompts/congelados.txt`). Os scripts se recusam a rodar no teste com um prompt não congelado.

### Anotação

A anotação teve quatro etapas, descritas em detalhe no [guia de anotação](docs/guia_anotacao.md):

1. **Caixas no Label Studio.** Sobre cada página anonimizada, desenhamos no [Label Studio](https://labelstud.io/) (ferramenta aberta de anotação de imagens) retângulos que marcam a resposta do aluno, as contas feitas fora da área da resposta, o enunciado e a pergunta. Cada caixa recebe o item da questão a que pertence (`Q5a`, por exemplo) e marcas opcionais: correção do professor dentro da caixa e questão objetiva. Leva cerca de 3 minutos por página.
2. **Recortes em ordem de leitura.** O JSON exportado do Label Studio entra no `preparar_dataset.py`, que corta as respostas na ordem de leitura e gera o **manifesto** (um registro por item, com os recortes, a matéria e o split).
3. **Transcrição em duas mãos.** Um modelo de linguagem (Claude) faz uma pré-anotação de cada recorte em LaTeX, seguindo o guia de convenções, e uma pessoa revisa tudo comparando com uma folha que mostra lado a lado o recorte e o rótulo compilado. A pessoa também anota os **erros do aluno** (`erros_aluno`: linha, o que foi escrito e o que seria o correto), que são a base da métrica de sobrecorreção. Os leitores avaliados (Qwen) nunca pré-anotam.
4. **Controle de qualidade.** Antes da pré-anotação, sorteamos uma amostra por prova (20 no total) para ser transcrita **às cegas**: a pessoa transcreveu sem ver a versão do modelo, e as divergências foram arbitradas. Na mesma convenção, as duas transcrições independentes diferem em **5,2% de CER**: esse é o piso de ruído dos rótulos. A revisão da primeira prova já mostrou por que o controle importa: a própria pré-anotação sobrecorrigiu o 1290 do aluno para 1296. Todos os 164 rótulos compilam.

<details>
<summary>Instalação do Label Studio e a interface do projeto</summary>

Num ambiente à parte (Python 3.12):

```bash
uv venv -p 3.12 ~/venvs/anotacao && source ~/venvs/anotacao/bin/activate
uv pip install label-studio
label-studio start --port 8080 --no-browser
```

Interface do projeto (*Settings > Labeling Interface > Code*):

```xml
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="conta_complementar" background="#AD8B00"/>
    <Label value="resposta" background="#D3F261"/>
    <Label value="enunciado" background="#389E0D"/>
    <Label value="pergunta" background="#5CDBD3"/>
  </RectangleLabels>
  <TextArea name="questao" toName="image" editable="true" perRegion="true"
            maxSubmissions="1" placeholder="questao (ex: Q5a)" rows="1"/>
  <Choices name="marca" toName="image" perRegion="true" choice="multiple">
    <Choice value="tem_marca_professor"/>
    <Choice value="questao_objetiva"/>
  </Choices>
</View>
```

- `resposta`: a região da resposta do aluno, que vira o recorte que o leitor vê. `conta_complementar`: contas fora da área da resposta, que entram depois dos recortes de resposta.
- `enunciado` e `pergunta`: só contexto (texto da questão); nunca vão para o leitor no experimento principal.
- `questao` (por caixa): o item a que a caixa pertence (`Q5` para o enunciado compartilhado; `Q5a`, `Q5b`… para pergunta e resposta). O manifesto agrupa as caixas por esse campo.
- `marca`: `tem_marca_professor` (correção do professor dentro da caixa, para o relatório por subgrupo) e `questao_objetiva`.

Regras das caixas e formato do JSON exportado: [docs/projeto.md §4.4](docs/projeto.md#44-label-studio) e [docs/guia_anotacao.md](docs/guia_anotacao.md).

</details>

### Métricas

| Métrica | O que mede, em termos simples |
|---|---|
| Compilação | fração das saídas cujo LaTeX compila (gera um documento sem erro) |
| Acerto exato (ExpRate) | a saída é idêntica ao rótulo, depois de normalizar diferenças só de notação |
| **CER** do bloco | quantos tokens LaTeX seria preciso inserir, apagar ou trocar para chegar ao rótulo, dividido pelo tamanho do rótulo (como no MathWriting). 0% é perfeito; acima de 100% significa que a saída tem muito mais lixo do que conteúdo certo |
| CER por linhas, sem ordem | o mesmo, emparelhando da melhor forma as linhas da saída com as do rótulo, para não punir duas vezes uma linha fora de lugar |
| Ordem | entre as linhas bem emparelhadas, fração que aparece na mesma sequência do rótulo |
| **Erros preservados** | para cada erro do aluno anotado, a saída manteve o que ele escreveu? |
| **Sobrecorreção** | para cada erro do aluno anotado, a saída trocou pelo valor correto? (inspirada na métrica PINK) O que não é nem preservado nem sobrecorrigido conta como "outro" (geralmente erro de leitura) |
| Custo | tentativas, tempo e tokens por amostra; horas de GPU |

Detalhes da régua de sobrecorreção: o normalizador aplica só equivalências de **notação** (nunca de conteúdo, nunca dentro de `\text{}`), igualmente a rótulos e saídas; traços de conta armada (`\hline`, `\underline`) viram um marcador comum; e um valor correto que o aluno escreveu em outra linha só conta como sobrecorreção se aparecer mais vezes na saída do que no rótulo.

Comparação pareada entre pipelines com o **teste de McNemar exato**; entre modelos, **bootstrap por prova**. Relatórios separados por respostas com mais de uma imagem, layout em colunas, marca do professor, rasuras, contas complementares e questões objetivas.

## Trabalhos futuros

- **Um revisor pequeno treinado.** Um modelo de texto pequeno (por exemplo, Qwen3.5-2B), que não vê a imagem e recebe o rascunho do leitor, treinado com ajuste supervisionado (SFT) e aprendizado por reforço (GRPO), usando a nota do validador como recompensa. A ideia é que ele corrija só o que é implausível como escrita, nunca o erro do aluno.
- **Cruzar o prompt com a nova tentativa.** A ablação testou os degraus do prompt e a nova tentativa separadamente; falta ver se a nova tentativa compensa um prompt mais solto (A0, A1), que hoje falha por formato.
- **Um VLM que anota.** Um modelo de visão e linguagem que faça a anotação para construir datasets de matemática manuscrita (caixas, transcrição e erros do aluno, com revisão humana) e que facilite a transposição para LaTeX e as inferências sobre a resolução, reduzindo o trabalho manual que foi o gargalo deste projeto.
- **Uma régua tolerante à notação.** Separar, na métrica de sobrecorreção, o erro de leitura da diferença só de notação (`-4\hat{\imath}` × `-4i`), que hoje caem juntos em "outro".
- **Mais alunos.** Com 16 provas no teste, só diferenças grandes entre modelos aparecem.

## Como reproduzir

**Local (anotação e avaliação, sem GPU):**

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
(cd ferramentas && npm install)          # validador KaTeX; ou: sudo apt install texlive-latex-extra
python -m pytest -q tests

# dataset: baixar e extrair em dataset/ (ver dataset/README.md, "Obter o dataset")
python validador.py dataset/rotulos/*.tex                # todo rótulo compila?
```

**Leitor (GPU):** a placa precisa fazer bf16 nas unidades de matriz (Ampere ou mais nova). Os pesos ocupam ~19 GB (Qwen3.5-9B), ~72 GB (Qwen3.5-35B-A3B) e ~114 GB (Qwen4-35B-A3B); os experimentos rodaram numa **H200 de 141 GB**. Ambiente: Python 3.12 com `requirements-gpu.txt` (ou `requirements-gpu-qwen4.txt` para o Qwen4, que pede uma versão mais nova do `transformers`) e pdflatex para o validador. Sem internet na máquina da GPU, baixe os pesos antes e exporte `HF_HUB_OFFLINE=1`.

```bash
hf download Qwen/Qwen3.5-35B-A3B --local-dir ~/modelos/Qwen3.5-35B-A3B
MODELO=~/modelos/Qwen3.5-35B-A3B SPLIT=dev NOME=dev_v1 bash executar/pipeline.sh   # pipelines 1 e 2
python avaliar.py --split dev --pred p1=predicoes/dev_v1_p1 --pred p2=predicoes/dev_v1_p2 --saida relatorios/dev_v1
```

`executar/pipeline.sh` aceita outro prompt (`PROMPT=`), o prompt no turno de sistema (`PAPEL=sistema`) e opções extras do leitor (`EXTRA=`); as predições são gravadas uma a uma, e uma execução interrompida retoma de onde parou.

**NPAD (supercomputador da UFRN):** os jobs SLURM usados no trabalho estão em `npad/` (testes de fumaça, pipelines, rodada de desenvolvimento e ablação), e o que se aprendeu sobre o ambiente (partição, cota de disco, nós sem git, jobs cancelados após 6 h) está em [docs/npad.md](docs/npad.md).

## Arquivos

| Arquivo | Papel |
|---|---|
| `leitor.py` | O leitor: `transcrever(imagens)` com prompt fixo. Backend `transformers` (bf16, métricas de GPU e confiança por token); `simulado` para testar o encanamento sem GPU |
| `gerar_rascunhos.py` | **Pipeline 1**: leitor em lote, uma predição por linha, retomável; mede a taxa de compilação |
| `loop_validador.py` | **Pipeline 2**: novas tentativas a partir dos mesmos rascunhos do pipeline 1 |
| `validador.py` | Compilação (pdflatex ou KaTeX) com a mensagem de erro, fidelidade por tokens (CER, acerto exato) e uma nota que combina as duas (0 se não compila, senão 1 − CER). Na linha de comando, checa se todos os rótulos compilam |
| `normalizador.py` | Tokenização LaTeX, divisão em linhas lógicas e equivalências de notação, aplicadas igualmente a rótulos e saídas |
| `avaliar.py` | Métricas por amostra e por linha, emparelhamento ótimo de linhas, ordem, sobrecorreção, McNemar exato, relatórios por subgrupo, custo |
| `preparar_dataset.py` | JSON do Label Studio → recortes em ordem de leitura + manifesto |
| `comum.py` | Manifesto, predições e metadados de execução, compartilhados pelos scripts |
| `fumaca_qwen.py` · `fumaca_pipeline.py` | Testes de fumaça do leitor (carga, memória, tempo, determinismo) e dos pipelines 1 e 2 (rascunhos sabotados para forçar a nova tentativa) |
| `prompts/` | Prompts versionados (`leitor_v1.txt` é o do resultado principal; `ablacao_a0..a2.txt`, a escada da ablação); `congelados.txt` lista os sha256 autorizados no teste |
| `executar/` | `pipeline.sh` (pipelines 1 e 2 de uma condição) e `rodada_dev.sh` (as condições do desenvolvimento), para qualquer máquina com GPU |
| `npad/` | Jobs SLURM e ambiente do NPAD |
| `ferramentas/` | Validador KaTeX (node), folha de revisão (recorte + rótulo compilado), folha das amostras cegas, concordância entre transcrições, bootstrap por prova, compilação com delimitador |
| `docs/` | [projeto.md](docs/projeto.md) (desenho), [guia_anotacao.md](docs/guia_anotacao.md) (convenções e manifesto), [npad.md](docs/npad.md) |
| `tests/` | Testes, inclusive um de ponta a ponta com dataset sintético e leitor simulado |

## Privacidade e dataset

O repositório é público, mas **os dados não**: as provas são de alunos reais, com uso autorizado só no âmbito da disciplina. O `.gitignore` exclui `dataset/` (exceto o README), imagens, predições, relatórios e logs. O dataset anonimizado (recortes, rótulos e manifesto) fica no Google Drive, com acesso sob pedido: [solicitar acesso](https://drive.google.com/file/d/1gfO-DhCsuOwLJalcQLm5-a12GZAhQzuY/view?usp=sharing). Como extrair e conferir está em [dataset/README.md](dataset/README.md).

## Referências

- Gervais, Fadeeva, Maksai. *MathWriting: A Dataset For Handwritten Mathematical Expression Recognition*. arXiv:2404.10690.
- Seong et al. *When VLMs 'Fix' Students: Identifying and Penalizing Over-Correction in the Evaluation of Multi-line Handwritten Math OCR*. arXiv:2604.22774.
- Lista completa em [docs/projeto.md](docs/projeto.md#16-referências).

## Como este projeto foi feito

Este projeto foi desenvolvido **com auxílio de IA e guiado por humano**. O código, os testes, as pré-anotações dos rótulos e boa parte da documentação foram escritos com o **Claude Opus 5.5** (Anthropic), pelo Claude Code. Os modelos *avaliados* são outra coisa: os três leitores Qwen (Qwen3.5-9B, Qwen3.5-35B-A3B e Qwen4-35B-A3B), que nunca participaram da anotação. As decisões foram humanas: a pergunta de pesquisa, o desenho dos experimentos, as previsões registradas antes de cada rodada, o congelamento do prompt, as decisões de como reportar cada resultado, a revisão de todos os rótulos, a anotação dos erros do aluno e as transcrições às cegas. O diário dessas decisões acompanhou todo o trabalho.

## Licença

Código sob a licença MIT ([LICENSE](LICENSE)). O dataset não é distribuído.
