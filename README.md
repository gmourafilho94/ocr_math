# OCR de respostas manuscritas de matemática para LaTeX

Converter fotos de resoluções manuscritas de questões abertas de matemática em LaTeX que **compila** e é **fiel ao que o aluno escreveu, inclusive aos erros dele**.

O risco central é a **sobrecorreção**: modelos de visão e linguagem fortes tendem a "consertar" silenciosamente os erros do aluno. Num sistema de apoio à correção, esse é o pior resultado possível, e é o que diferencia este trabalho de um benchmark comum de OCR (ver *When VLMs 'Fix' Students*, arXiv:2604.22774).

Projeto da disciplina de Deep Learning (UFRN). O desenho completo está em [docs/projeto.md](docs/projeto.md).

## Pergunta de pesquisa

- **Trabalho 1** (este, prazo 08/12/2026): *o quanto um VLM pronto transcreve com fidelidade respostas manuscritas de matemática, e uma nova tentativa guiada por um validador melhora essa fidelidade sem aumentar a sobrecorreção?*
- **Trabalho 2** (depois): *um estágio de revisão treinado por RL (SFT + GRPO) melhora a fidelidade em relação ao VLM sozinho e ao VLM com nova tentativa, sem aumentar a sobrecorreção?*

## Arquitetura

```
Foto ──► Qwen3.5-35B-A3B (LEITOR, congelado) ──► rascunho LaTeX ──► [Trabalho 2: revisor 2B treinado] ──► LaTeX final
              ▲                                       │
              └──── erro do compilador (pipeline 2) ◄─┘  Validador (JUIZ, código sem IA)
```

| Pipeline | O que muda | Treino |
|---|---|---|
| 1. Qwen sozinho | a foto vira o rascunho, que é a saída final | não |
| 2. Qwen + nova tentativa | se o rascunho não compilar, a mensagem de erro volta ao Qwen com a foto (até 3 tentativas no total) | não |
| 3. Revisor com SFT | Trabalho 2 | sim |
| 4. Revisor com SFT + GRPO | Trabalho 2 | sim |

Cada pipeline muda **uma única coisa** em relação ao anterior, e todos partem do **mesmo rascunho** do leitor.

O uso do leitor é encapsulado em `leitor.transcrever(imagens)`: **prompt fixo + imagem → LaTeX**. Ele roda com `transformers`, **pesos originais em bf16** (sem conversão nem quantização), em PyTorch/CUDA, a mesma pilha em que o revisor do Trabalho 2 será treinado. Cada execução grava a identidade dos pesos, as versões, a memória da GPU e a confiança de cada token gerado.

## Arquivos

| Arquivo | Papel |
|---|---|
| `normalizador.py` | Tokenização LaTeX, divisão em linhas lógicas e equivalências de **notação** (nunca de conteúdo, nunca dentro de `\text{}`), aplicadas igualmente a rótulos e saídas |
| `validador.py` | Compilação (pdflatex ou KaTeX) com a mensagem de erro, fidelidade por tokens (CER, acerto exato) e a nota do Trabalho 2. Na linha de comando, checa se todos os rótulos compilam |
| `preparar_dataset.py` | JSON do Label Studio → recortes em ordem de leitura + manifesto (prefixo do nome removido, % → pixels, duplicatas, agrupamento por questão; preserva campos do anotador) |
| `leitor.py` | O leitor: `transcrever(imagens)` com prompt fixo. Backend `transformers` (bf16, métricas de GPU e confiança por token); `simulado` para testar o encanamento sem GPU |
| `gerar_rascunhos.py` | **Pipeline 1**: Qwen em lote, uma predição por linha, retomável; mede a taxa de compilação |
| `loop_validador.py` | **Pipeline 2**: novas tentativas a partir dos mesmos rascunhos do pipeline 1 |
| `avaliar.py` | Métricas por amostra e por linha, emparelhamento ótimo de linhas, ordem, sobrecorreção, McNemar exato, relatórios por subgrupo, custo |
| `fumaca_qwen.py` | Teste de fumaça do leitor: carga, memória, tempo, determinismo, várias imagens, raciocínio, prompt fixo compila |
| `fumaca_pipeline.py` | Teste de fumaça dos pipelines 1 e 2: mini-dataset sintético e rascunhos sabotados para forçar a nova tentativa; mede se a correção preservou o conteúdo |
| `prompts/` | Prompts versionados; `congelados.txt` lista os sha256 autorizados no teste |
| `executar/` | `pipeline.sh` (pipelines 1 e 2 de uma condição) e `rodada_dev.sh` (as quatro condições do desenvolvimento), para qualquer máquina com GPU; num agendador de jobs, chame-os de dentro do job |
| `ferramentas/` | Validador KaTeX (node), folha de revisão (recorte + rótulo compilado), folha das amostras cegas, concordância entre transcrições, bootstrap por prova |
| `docs/guia_anotacao.md` | Guia de anotação versionado (convenções, manifesto, `erros_aluno`) |
| `tests/` | Testes, inclusive um de ponta a ponta com dataset sintético e leitor simulado |

## Como usar

**Local (anotação e avaliação, sem GPU):**

```bash
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
(cd ferramentas && npm install)          # validador KaTeX; ou: sudo apt install texlive-latex-extra
python -m pytest -q tests

python preparar_dataset.py export_label_studio.json     # recortes + dataset/manifesto.jsonl
python validador.py dataset/rotulos/*.tex                # todo rótulo compila?
```

**Leitor (GPU):** os pesos bf16 do Qwen3.5-35B-A3B ocupam ~72 GB; uma placa de 80 GB fica no limite (ativações e imagens), então use uma de mais memória ou divida o modelo em duas (`device_map="auto"`). A placa precisa fazer bf16 nas unidades de matriz (Ampere ou mais nova): em fp16 seria outro modelo. Ambiente: Python 3.12 e `requirements-gpu.txt`; pdflatex (TeX Live ou TinyTeX) para o validador. Sem internet na máquina da GPU, baixe os pesos antes e exporte `HF_HUB_OFFLINE=1`.

```bash
hf download Qwen/Qwen3.5-35B-A3B --local-dir ~/modelos/Qwen3.5-35B-A3B
MODELO=~/modelos/Qwen3.5-35B-A3B SPLIT=dev NOME=dev_v1 bash executar/pipeline.sh   # pipelines 1 e 2
python avaliar.py --split dev --pred p1=predicoes/dev_v1_p1 --pred p2=predicoes/dev_v1_p2 --saida relatorios/dev_v1
```

**Disciplina do teste:** o prompt é escolhido no `dev` e congelado (`sha256sum prompts/leitor_vN.txt >> prompts/congelados.txt`). Os scripts se recusam a rodar no `teste` com um prompt não congelado.

## Anotação das caixas (Label Studio)

As caixas de resposta, enunciado e pergunta foram desenhadas no [Label Studio](https://labelstud.io/) sobre as páginas anonimizadas; o JSON exportado é a entrada do `preparar_dataset.py`. Instalação num ambiente à parte (Python 3.12, porque o `pip` do sistema não compilou o NumPy):

```bash
uv venv -p 3.12 ~/venvs/anotacao && source ~/venvs/anotacao/bin/activate
uv pip install label-studio
label-studio start --port 8080 --no-browser
```

Projeto criado com esta interface (*Settings > Labeling Interface > Code*):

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

- `resposta`: a região da resposta do aluno; vira o recorte que o leitor vê. `conta_complementar`: contas fora da área da resposta, que entram depois dos recortes de resposta.
- `enunciado` e `pergunta`: só contexto (texto da questão), nunca vão para o leitor no experimento principal.
- `questao` (por caixa): o item a que a caixa pertence (`Q5` para o enunciado compartilhado; `Q5a`, `Q5b`… para pergunta e resposta). O manifesto agrupa as caixas por esse campo.
- `marca`: `tem_marca_professor` (correção do professor dentro da caixa, para o relatório por subgrupo) e `questao_objetiva` (rascunho de questão objetiva).

Regras de caixa e formato do JSON exportado: [docs/projeto.md §4.4](docs/projeto.md#44-label-studio) e [docs/guia_anotacao.md](docs/guia_anotacao.md).

## Métricas

| Métrica | Definição |
|---|---|
| Compilação | fração das saídas que compilam |
| Acerto exato (ExpRate) | bloco idêntico ao rótulo após normalizar |
| CER do bloco | distância de edição por tokens LaTeX / tokens do rótulo (como no MathWriting) |
| CER por linhas, sem ordem | emparelhamento ótimo entre linhas da saída e do rótulo; erros dos pares + linhas sem par |
| Ordem | entre as linhas bem emparelhadas, fração na sequência do rótulo |
| **Sobrecorreção** | para cada erro do aluno anotado (`erros_aluno`), a saída preservou o trecho escrito, "consertou" para o correto, ou errou de outro jeito? (inspirada na métrica PINK) |
| Custo | tentativas, tempo e tokens por amostra; horas de GPU |

Comparação pareada entre pipelines com o **teste de McNemar exato**. Relatórios separados por `n_imagens > 1`, `layout_colunas`, `tem_marca_professor`, rasuras, contas complementares e matéria.

## Privacidade

O repositório é público, mas **os dados não**: as provas são de alunos reais, com uso autorizado só no âmbito da disciplina. O `.gitignore` exclui `dataset/` (exceto o README), imagens, predições, relatórios por amostra e logs. As páginas são anonimizadas (retângulo preto sólido sobre nome e matrícula, imagem achatada) antes de qualquer envio, e a chave nome → `aluno_id` fica fora do repositório.

## Referências

- Gervais, Fadeeva, Maksai. *MathWriting: A Dataset For Handwritten Mathematical Expression Recognition*. arXiv:2404.10690.
- Seong et al. *When VLMs 'Fix' Students: Identifying and Penalizing Over-Correction in the Evaluation of Multi-line Handwritten Math OCR*. arXiv:2604.22774.
- Shao et al. *DeepSeekMath* (origem do GRPO), 2024.
- Lista completa em [docs/projeto.md](docs/projeto.md#16-referências).

## Licença

Código sob a licença MIT ([LICENSE](LICENSE)). O dataset não é distribuído.
