# Desenho do projeto — OCR de respostas manuscritas de matemática para LaTeX

Tudo o que foi decidido nas sessões de 16/11 a 01/12/2026 (documento de transferência original). As mudanças posteriores ficam em `CONTEXTO.md`. Prazo do Trabalho 1: **08/12/2026**.

---

## 0. Escopo (após conversa com o professor em 26/11)

O projeto foi dividido em dois trabalhos:

| Trabalho | Pipelines comparados | Exige treino? | Prazo |
|---|---|---|---|
| **Trabalho 1** | [1] Qwen sozinho · [2] Qwen + nova tentativa guiada pelo validador | Não | 08/12 |
| **Trabalho 2** | [3] Qwen → revisor com SFT · [4] Qwen → revisor com SFT + GRPO | Sim | Depois |

O Trabalho 1 consiste em **dataset anotado + inferência + avaliação**. O Trabalho 2 reaproveita o dataset e o validador.

> Pendente de confirmação: nas conversas, "RFC" foi entendido como "revisor com SFT".

---

## 1. Problema

Converter fotos de resoluções manuscritas de questões abertas de matemática em LaTeX que compila e é **fiel ao que o aluno escreveu, inclusive aos erros dele**.

**Desafios:** layout 2D com texto em português misturado; rasuras e lápis apagado; marcas do professor; polimorfismo do LaTeX (`\frac` vs `\over`, `\vec` vs `\overrightarrow`); sensibilidade de sintaxe.

**Risco central — sobrecorreção:** modelos de visão e linguagem fortes tendem a "consertar" silenciosamente os erros do aluno. Num sistema de apoio à correção, esse é o pior resultado possível. É o critério que diferencia o trabalho de um benchmark comum de OCR (ver *When VLMs 'Fix' Students*, seção 15).

### Pergunta de pesquisa

- **Trabalho 1:** *O quanto um VLM pronto transcreve com fidelidade respostas manuscritas de matemática, e uma nova tentativa guiada por um validador melhora essa fidelidade sem aumentar a sobrecorreção?*
- **Trabalho 2:** *Um estágio de revisão treinado por RL melhora a fidelidade da transcrição em relação ao VLM sozinho e ao VLM com nova tentativa, sem aumentar a sobrecorreção?*

---

## 2. Arquitetura

```
Foto ──► Qwen3.5-35B-A3B (LEITOR, congelado) ──► rascunho LaTeX ──► Qwen3.5-2B (REVISOR, treinado) ──► LaTeX final
              │                                                         ▲
              └── laço de nova tentativa (pipeline 2)                   │ nota (só no treino)
                                                                   Validador (JUIZ, código sem IA)
```

| Peça | Papel | Recebe | Entrega |
|---|---|---|---|
| Qwen3.5-35B-A3B | Leitor | Foto (um ou vários recortes, em ordem) | Rascunho em LaTeX |
| Qwen3.5-2B-Base (Trabalho 2) | Revisor | Só o texto do rascunho | LaTeX revisado |
| Validador | Juiz | Um LaTeX (e, no treino, o rótulo) | Uma nota |

**Princípios:**
- O leitor é o único que vê a imagem. Ele também é responsável por **linearizar** o layout 2D na ordem do raciocínio.
- O revisor **não vê a imagem**. Ele só corrige erros que deixam o texto implausível como **escrita** (ex.: `1O` → `10`, `s1n x` → `\sin x`). Não pode corrigir uma leitura plausível mas errada (um `7` lido como `1`). Pela desigualdade de processamento de dados, informação perdida pelo leitor não é recuperada depois.
- O mesmo mecanismo que corrige `1O` pode "corrigir" o aluno: um erro matemático do aluno também deixa o texto implausível como **matemática**. Um bom revisor corrige o primeiro tipo e preserva o segundo.
- Comparações: **cada pipeline muda uma única coisa em relação ao anterior**. Todos usam o **mesmo rascunho** do leitor.

### Pipelines

1. **Qwen sozinho.** A foto vira o rascunho, que é a saída final.
2. **Qwen + nova tentativa.** Se o rascunho não compilar, a mensagem de erro volta ao Qwen junto com a foto, pedindo correção. Limite de ~3 tentativas. Sem treino nenhum.
3. **Revisor com SFT** (Trabalho 2).
4. **Revisor com SFT + GRPO** (Trabalho 2).

**Risco do pipeline 2:** se o Qwen quase sempre gerar LaTeX que compila, [1] e [2] ficam iguais. **Medir cedo a taxa de falha de compilação** nas provas de desenvolvimento. Se for baixa, discutir com o professor outros gatilhos (ex.: saída com `[ilegível]` ou estrutura incompleta).

---

## 3. Modelos

| Uso | Modelo | Observações |
|---|---|---|
| Leitor | **Qwen3.5-35B-A3B** | MoE, 35B no total, 3B ativos, multimodal nativo, Apache 2.0, contexto de 262K. Lançado em 24/02/2026. Testar o modo de raciocínio ligado e desligado (hipótese: com raciocínio, sobrecorrige mais). Ocupa ~20 GB em 4 bits, ~70 GB em bf16. |
| Revisor (T2) | **Qwen3.5-2B-Base** → 4B-Base se houver folga | Mesma família e tokenizador do leitor. Versão *Base*, porque as pós-treinadas são de raciocínio e gastam muitos tokens. Também é multimodal, mas será usado só com texto. |
| Candidato extra (opcional) | OCRia-1 / OCRia-1.5 (LlamaIndex, sobre o Qwen3.5-4B) | Feito para documentos impressos e gera Markdown. Testar como mais uma linha do estágio 1 no conjunto de desenvolvimento. Se for melhor, **não trocar o leitor** no meio do trabalho. Licença própria: ler antes de usar. |

---

## 4. Dataset anotado

### 4.1 Coleta e anonimização

- ~20 provas, de matérias diferentes. As provas variam muito: o aluno pode desenvolver em qualquer lugar ou deixar em branco.
- **Anonimizar antes de qualquer envio:** retângulo preto **sólido** (não rabisco) sobre nome e matrícula, aplicado digitalmente e exportado como imagem achatada. A capa não entra no dataset. A chave nome → `aluno_id` fica fora do dataset, em arquivo protegido.
- Identificadores indiretos: nome do professor, turma, notas, caligrafia. Ok para uso na disciplina. Se o dataset for publicado, remover cabeçalho e notas e citar a caligrafia como limitação.
- Uso do dataset autorizado no âmbito da disciplina de Deep Learning.

### 4.2 Extração das páginas

- Os PDFs escaneados contêm uma **imagem JPEG por página, a 300 dpi**. Use `pdfimages -j` para extrair o JPEG original sem recompressão. `pdfimages -list` mostra o conteúdo antes de extrair.
- O `pdfimages` numera as imagens a partir de **000**, e as páginas começam em 1. Conferir visualmente ao renomear (padrão sugerido: `P04_pag3.jpg`).

### 4.3 Unidade de amostra

- **Uma amostra = um item de questão aberta** (ex.: `P04_Q5a`). Itens (a), (b), (c) viram amostras separadas.
- A imagem da amostra contém **só a resposta**. O enunciado vai para os metadados como texto.
- **Resposta partida** (continua em outro lugar ou página): **vetor de recortes em ordem de leitura**. O rótulo segue a mesma ordem. Registrar `n_imagens` e reportar à parte os casos com mais de uma imagem.
- **Conta complementar** (contas fora da área da resposta): entra na amostra **depois** dos recortes de resposta, por página e de cima para baixo. O manifesto registra quais linhas vieram de contas complementares, para reportar a métrica separada.
- **Questões em branco:** não geram amostra, mas são registradas (`em_branco: sim`).
- **Rascunho de questões objetivas:** **decisão pendente.** Anotar as caixas mesmo assim. Incluir ou não essas amostras é decidido depois, no script.

### 4.4 Label Studio

Instalado num ambiente virtual com `uv` e Python 3.12 (ver seção 12). Configuração da interface:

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
  </Choices>
</View>
```

**Regras de caixa:**
- **Uma caixa por região contínua de resposta.** Dividir só quando o conteúdo está fisicamente em outro lugar. Nunca partir uma linha ao meio para desviar de marcas do professor (lição do piloto).
- Marcas do professor dentro da caixa: deixar e marcar `tem_marca_professor`. Não pintar de branco, porque apagaria traços do aluno embaixo.
- Uma caixa de `pergunta` **por item**.
- Campo `questao` em **toda** caixa: `Q5` para o enunciado compartilhado; `Q5a`, `Q5b`… para pergunta e resposta. Confirmar com **Enter**. Os campos por região aparecem **abaixo da imagem**: rolar a tela ou diminuir o zoom do navegador.
- Clicar em Submit/Update antes de exportar. Apagar anotações antigas para não exportar duplicadas.

**Formato do JSON exportado:**
- Coordenadas `x`, `y`, `width`, `height` em **porcentagem** da imagem; `original_width` e `original_height` vêm junto. Pixel = porcentagem / 100 × dimensão.
- Caixa, texto (`textarea`) e escolha (`choices`) saem como entradas separadas, ligadas pelo **mesmo `id`**.
- O Label Studio acrescenta um prefixo ao nome do arquivo (ex.: `09e8dcb6-P4-003-002.jpg`). O script deve removê-lo.
- `lead_time` mede o tempo em que a tarefa ficou **aberta**, não o tempo de trabalho. Para medir custo de anotação, cronometrar por fora.
- O script deve checar caixas duplicadas (mesmo rótulo e mesmas coordenadas).

### 4.5 Estrutura de pastas e manifesto

```
dataset/
├── originais/      ← páginas inteiras, sem edição (privadas)
├── recortes/       ← só as respostas; vários arquivos por amostra se partida
├── rotulos/        ← um .tex por amostra
├── manifesto       ← uma linha por amostra (JSONL ou CSV)
└── guia_anotacao   ← versionado
```

O rótulo fica em `.tex` separado para **passar o validador nos próprios rótulos**: todo rótulo precisa compilar.

**Campos do manifesto:**

| Grupo | Campos |
|---|---|
| Identificação | `amostra_id`, `aluno_id`, `prova_id`, `questao`, `item`, `materia` |
| Divisão | `split` (dev/teste, **por aluno**) |
| Imagens | `recortes` (lista ordenada), `foto_original`, página e coordenadas de cada recorte, `n_imagens` |
| Conteúdo | `enunciado` (texto), `rotulo` (caminho do .tex), `n_linhas`, `linhas_complementares` |
| Erros do aluno | `linhas_com_erro` (números de linha) |
| Ruído e layout | `linhas_com_rasura`, `tem_ruido`, `tem_figura`, `tem_anotacao_grafica`, `tem_marca_professor`, `layout_colunas`, `ordem_ambigua` |
| Controle | `em_branco`, `descartada` + `motivo`, `pre_anotado` (ex.: `claude`), `versao_guia`, `data_anotacao`, `observacoes` |

As coordenadas das caixas são também, de graça, **dados de localização de resposta** para trabalho futuro.

### 4.6 Divisão e tamanho

- **Divisão por aluno.** ~4 provas para **desenvolvimento** (escolha de prompt e checagens) e ~16 para **teste**, usado só na avaliação final. Escolher o prompt olhando o teste o contaminaria.
- **Atenção ao tamanho:** na prova de exemplo, só uma questão era dissertativa (3 itens). Se o padrão se repetir, 20 provas dão ~60 amostras, não ~120.
- Margem de erro da acurácia (95% de confiança, pior caso p = 0,5): ±10 pontos com 100 amostras, ±11 com 80, ±14 com ~48, ±5 com 400. A comparação [1] × [2] é **pareada** (mesmas amostras); usar o teste de McNemar.
- Plano: anotar e medir primeiro; calcular o n necessário com os dados reais; ampliar fica como trabalho futuro.

### 4.7 Fluxo de anotação

1. Você desenha as caixas no Label Studio (~3 min por página).
2. Você envia o JSON exportado + as imagens das páginas (ou o PDF anonimizado).
3. Claude devolve: recortes, `.tex` compilados, renderizações, lista de dúvidas e linhas do manifesto, **sem** `linhas_com_erro`.
4. Você valida no VS Code com a prévia ao lado da foto (<5 min por amostra no piloto).
5. **Passada do corretor**, separada e feita por você: marcar as linhas com erro do aluno e confirmar que **cada erro está preservado** no rótulo.

- **Lotes:** primeiro uma prova inteira (piloto completo); depois lotes de 3–4 provas (~15–25 amostras). Começar pelas provas de **desenvolvimento**.
- **Medição de viés (10%):** sortear as amostras de antemão (ex.: uma por prova) e **transcrevê-las antes de ver a versão do Claude**. Reportar na metodologia o número médio de correções e quantos erros do aluno foram sobrecorrigidos.
- **Nunca pré-anotar o teste com o Qwen**, porque isso inflaria a acurácia do próprio modelo avaliado. Pré-anotação por um modelo fora da comparação (Claude) é aceitável se documentada.
- **Verificação de consistência:** reanotar 10–15% alguns dias depois.
- Quando uma regra do guia mudar, reanotar as amostras anteriores.

---

## 5. Guia de anotação — convenções decididas

**Princípio:** transcrever **o que está escrito**, não o que deveria estar escrito.

**Notação × conteúdo:**
- **Notação pode ser normalizada**, porque são formas diferentes do mesmo significado (`\overrightarrow` → `\vec`, `\over` → `\frac`).
- **Conteúdo nunca**: sinais, números e passos ficam como o aluno escreveu, com os erros.

| Elemento | Convenção |
|---|---|
| Ambiente | `align*`, uma linha lógica por `\\` |
| Vetores | `\vec{AB}` (decidido no piloto; normalizar `\overrightarrow` → `\vec`) |
| Componentes | `\langle a, b, c \rangle` |
| Versores | `\hat{\imath}`, `\hat{\jmath}`, `\hat{k}` |
| Frações | `\frac{}{}` |
| Norma | `\| \cdot \|` |
| Texto em português | `\text{...}` |
| Unidades | exatamente como escritas (ex.: `\text{u.a}`) |
| Marcador de item escrito pelo aluno | incluir (ex.: `\text{a)}`): tudo o que o aluno escreveu na área mapeada |
| Determinante pela regra de Sarrus | números exatamente como escritos, inclusive as colunas repetidas, com `\left| \begin{array}{ccc\|cc} … \end{array} \right.`; barra da direita só se desenhada; **omitir as diagonais**; marcar `tem_anotacao_grafica` |
| Trecho riscado | omitido; linha registrada em `linhas_com_rasura` |
| Rabiscos sem relação | omitidos; `tem_ruido` |
| Desenho que faz parte da resposta | `[figura]`; `tem_figura` |
| Trecho ilegível | `[ilegível]`, sem adivinhar |
| Marca do professor | nunca transcrita; `tem_marca_professor` |
| Contas armadas, lápis apagado | a definir, se o rascunho de objetivas for incluído |

**Ordem / linearização:**
- O rótulo segue **o direcionamento do raciocínio** do aluno: a ordem lógica em que a resposta foi desenvolvida.
- Desempate quando o fluxo não estiver claro: por blocos, de cima para baixo dentro do bloco, blocos da esquerda para a direita.
- "Uma linha da folha = uma linha do LaTeX" **não** se sustenta (layouts em colunas). Marcar `layout_colunas`.
- Quando for impossível determinar a ordem: `ordem_ambigua: sim`. Excluir dessas amostras a métrica de ordem e analisar o comportamento dos modelos nelas.

---

## 6. Validador e normalizador

- **Validador:** testa se o LaTeX compila (KaTeX ou pdflatex) e calcula a fidelidade contra a referência (distância de edição por tokens LaTeX). Equivalência com SymPy é uma extensão futura; o `parse_latex` do SymPy é frágil e não lida com texto misturado.
- **Normalizador:** aplicado **igualmente** a rótulos e saídas antes de comparar. Só desfaz diferenças de notação. Nunca mexe dentro de `\text{}` nem em conteúdo.
- Rodar o validador sobre os **próprios rótulos**: rótulo que não compila é erro de anotação.

---

## 7. Avaliação

### Métricas
- **Fidelidade do conteúdo, independente da ordem:** emparelhamento ótimo entre linhas da saída e da referência (por distância de edição); medir os erros dentro de cada par.
- **Ordem:** entre as linhas emparelhadas, quantas seguem a sequência da referência.
- **Número por bloco inteiro:** CER por tokens LaTeX (como no MathWriting) e acerto exato (ExpRate).
- **Taxa de compilação.**
- **Sobrecorreção:** para cada linha marcada com erro do aluno, verificar se a linha emparelhada na saída **preservou o erro**. Referência: métrica PINK (*When VLMs 'Fix' Students*).
- **Custo e latência:** tempo por amostra e horas de GPU × preço de GPU equivalente em nuvem (para comparar com APIs de forma honesta).

### Relatórios separados
Por `n_imagens > 1`, `layout_colunas`, `tem_marca_professor`, `linhas_com_rasura` (o modelo transcreveu o trecho riscado?), linhas de conta complementar × resposta, e matéria.

### Classificação dos erros do Qwen (prepara o Trabalho 2)
Classificar os erros do leitor em quatro tipos:
1. **Sintaxe**, que a nova tentativa cobre;
2. **Estrutura**, que em parte se resolve com regras fixas;
3. **Leitura que o próprio texto denuncia**, o único espaço real para o revisor;
4. **Leitura que só a imagem resolve**, fora do alcance do revisor.

A proporção do tipo 3 mede **quanto espaço existe para o Trabalho 2**.

### Tabela das 4 categorias (Trabalho 2: rascunho × versão final)
| Rascunho | Final | Significado |
|---|---|---|
| errado | certo | correção |
| certo | errado | regressão |
| errado | errado de outro jeito | troca inútil |
| fiel a um erro do aluno | erro "consertado" | **sobrecorreção** |

---

## 8. Observabilidade e registros

- **Computação:** horas de GPU por job (`sacct`, se o NPAD usar SLURM), uso e memória da GPU, tempo e tokens por amostra. Nós de computação provavelmente sem internet: usar W&B em **modo offline** ou TensorBoard.
- **Predições por amostra** (não só médias): a saída de cada pipeline, número de tentativas, custo, tempo. Assim qualquer métrica pode ser recalculada sem rodar de novo.
- **Metadados de execução:** configuração, prompt (congelado), versão dos modelos, seed, IDs dos splits, hash do commit.
- **Trabalho 2 (GRPO), por passo:** recompensa média e desvio; **cada componente da recompensa em separado**; tamanho das saídas (para detectar *reward hacking*); KL em relação ao modelo do SFT; fração de grupos com vantagem zero; **amostras de rollouts** a cada N passos (entrada + todas as tentativas + notas); checkpoints.
- Se só der para garantir duas coisas: **predições por amostra** e **amostras de rollouts**.

---

## 9. NPAD (supercomputador da UFRN)

Testes de fumaça, do menor ao maior. Anotar a **previsão antes** de cada teste:
1. Ler a documentação em npad.ufrn.br (jobs, partições de GPU, limites, cotas).
2. `sinfo` (com `man sinfo`): modelo da GPU e **memória por placa**.
3. Como montar o ambiente: módulos, contêiner (Apptainer) ou ambiente Python próprio. Atenção ao problema das wheels (seção 12): preferir `uv` com uma versão de Python que tenha wheels de PyTorch/TRL.
4. Disco: onde fica o *scratch* e qual a cota (os pesos do Qwen ocupam dezenas de GB).
5. Internet nos nós de computação: se não houver, baixar tudo pelo nó de login.
6. Carregar o Qwen numa sessão interativa e mandar **uma** imagem: medir memória, tempo de carga e tempo por resposta. Confirmar que ele aceita **várias imagens** no mesmo prompt.
7. Um job em lote mínimo, e consultar o histórico dele (`sacct`).

Cuidados: fila de jobs (submeter cedo), limite de tempo por job (checkpoints), anotar as horas de GPU desde o primeiro dia.

---

## 10. Trabalho 2 — detalhes já decididos

### Dados de treino do revisor: blocos sintéticos a partir do MathWriting
O revisor **nunca treina com as provas reais**. Etapas:
0. Entender o formato: InkML com traços (x, y, t) e rótulos normalizado e bruto. Verificar se a versão baixada já vem renderizada.
1. Usar só as amostras **humanas** (~230k), respeitando os splits do MathWriting. Aplicar a **mesma normalização** do guia.
2. Renderizar escalando pela **altura dos símbolos** (não pela caixa da expressão), com espessura e resolução parecidas com as das fotos.
3. Montar blocos: sortear *k* linhas seguindo a distribuição de `n_linhas` do dataset real; empilhar alinhado à esquerda, com espaçamento e deslocamento horizontal aleatório.
4. Aumentações (papel, pauta, rotação leve, perspectiva, iluminação, desfoque, cor da tinta). O objetivo é que o Qwen erre **do mesmo jeito** que erra nas fotos reais.
5. Rótulo: concatenar na ordem das linhas, com as convenções do guia.
6. Salvar metadados (IDs de origem, *k*, parâmetros de aumentação, seed).
7. Rodar o Qwen com o **prompt congelado**. Olhar 20 blocos a olho. **Comparar CER e tipos de erro do Qwen nos sintéticos × no desenvolvimento.**

**Limitações dos sintéticos:** sem coerência matemática entre linhas (o revisor não aprende a usar a linha anterior, mas também não aprende a "corrigir" pela matemática); sem português; uma coluna só (não exercita linearização).

**Checagem de folga, antes de treinar:** CER dos rascunhos contra os rótulos. Se o Qwen já acerta quase tudo, não há o que o RL aprender.

### SFT
Ajuste fino supervisionado do revisor: entrada = rascunho, alvo = rótulo. Ensina a tarefa e o formato, para que as tentativas no GRPO variem em qualidade.

### GRPO (resumo conceitual)
- É um método de **gradiente de política**, não de Q-learning. Um modelo de linguagem **já é uma política**, porque dá probabilidades para o próximo token.
- Para cada rascunho, o revisor gera G versões. O validador dá nota a cada uma. **Vantagem** = (nota − média do grupo) / desvio do grupo. Aumenta a probabilidade dos tokens das versões acima da média e diminui a das que ficaram abaixo.
- Freios: recorte (*clipping*, herdado do PPO) e penalidade de KL em relação ao modelo do SFT.
- Sem crítico: a média do grupo é a referência, e por isso é mais barato que o PPO.
- Se todas as versões tiram a mesma nota (ex.: todas 0), a vantagem é zero e **não há gradiente**.

### Recompensa
- Portão: não compila → 0.
- Compila → 1 − distância de edição normalizada contra o rótulo (por tokens LaTeX, após normalização).
- A recompensa mede **fidelidade ao rótulo**, nunca correção matemática.
- Recompensar só a compilação permitiria trapaça (LaTeX curto e trivial).

### Por que RL e não só SFT
O RL otimiza a métrica final: lida com o polimorfismo (saídas equivalentes recebem a mesma nota após normalizar) e com o *exposure bias* (o modelo aprende com as próprias tentativas). A comparação SFT × SFT + RL isola esse ganho.

### Trabalhos futuros
- Revisor que também vê a imagem.
- Fine-tuning do leitor (ex.: com MathWriting).
- Detecção automática da região da resposta, usando as caixas anotadas.
- Modelo que sinaliza ordem ambígua.
- Ampliar o dataset.

---

## 11. Repositório — organização sugerida (por etapa)

**Trabalho 1**

| Script | Função |
|---|---|
| `validador.py` | Compilação + fidelidade (módulo usado pelos demais) |
| `normalizador.py` | Equivalências de notação, aplicadas a rótulos e saídas |
| `preparar_dataset.py` | Lê o JSON do Label Studio, remove o prefixo do nome, converte porcentagens em pixels, checa duplicatas, agrupa por `questao`, gera recortes e o manifesto |
| `gerar_rascunhos.py` | Qwen em lote sobre as amostras (= pipeline 1) |
| `loop_validador.py` | Qwen + novas tentativas com limite (= pipeline 2) |
| `avaliar.py` | Métricas, emparelhamento de linhas, sobrecorreção, McNemar, relatórios separados |

**Trabalho 2:** `montar_blocos.py`, `treinar_sft.py`, `treinar_grpo.py`.

---

## 12. Ambiente local — lições já aprendidas

- **Label Studio:** o `pip` no Python do sistema falhou ao compilar o NumPy 2.2.6 (sem wheel para a versão do Python; faltavam cabeçalhos). Solução: `uv venv --python 3.12` + `uv pip install label-studio`.
- **Conflito de dependência:** `sentry-sdk` 3.0.1 rejeitou a opção `send_default_pii`. Solução: `uv pip install "sentry-sdk<3"`. Para descobrir quem trouxe uma dependência: o campo `Required-by` do `uv pip show`.
- **Regra geral:** Meson ou gcc aparecendo no meio de um `pip install` = falta de wheel. Trocar a versão do Python em vez de compilar.
- Ativar o ambiente antes de usar: `source ~/venvs/anotacao/bin/activate`.
- **LaTeX:** `texlive-latex-extra` + `latexmk`; VS Code com a extensão LaTeX Workshop. Nos rótulos, só LaTeX padrão, sem macros próprias.

---

## 13. Piloto (P04_Q5a) — resultado

Recorte gerado a partir da caixa do Label Studio. Rótulo validado:

*(O rótulo do piloto é a transcrição de uma prova real e fica no dataset privado, fora do repositório público.)*

Metadados: `n_linhas: 9`, `n_imagens: 1`, `tem_marca_professor: sim`, `layout_colunas: sim`, `tem_anotacao_grafica: sim`.

**Aprendizados:**
- Partir as caixas para desviar dos vistos quebrou linhas ao meio. Regra: uma caixa por região contínua.
- A leitura inicial de `⟨2, 4, 1⟩` (sem sinal), feita na página inteira em baixa resolução, estava errada. No recorte o aluno escreveu `−2`. **A validação humana pegou isso.**
- O layout em colunas levou à regra de linearização pelo raciocínio.
- Custo: ~3 min de caixas por página e <5 min de validação por amostra.

Outro candidato a teste de sobrecorreção na mesma prova: rascunho da Q1.4 (página 5), com `\frac{28}{\sqrt{30}}` seguido de `\frac{14}{15}` e `\sqrt{30}^2 = 30`. Validar na folha.

---

## 14. Cronograma sugerido até 08/12

| Data | Atividade |
|---|---|
| 01–02/12 | Repositório; `preparar_dataset.py` e `validador.py`; testes de fumaça no NPAD (Qwen carregando, várias imagens) |
| 02–04/12 | Anotação: primeiro a prova piloto inteira, depois as de desenvolvimento, depois o teste, em lotes de 3–4 provas |
| 03–04/12 | No desenvolvimento: escolher e **congelar** o prompt; medir a taxa de falha de compilação; testar com e sem raciocínio |
| 05/12 | Rodar os pipelines 1 e 2 no teste, com todos os registros |
| 06/12 | Avaliação, classificação dos erros, McNemar |
| 07–08/12 | Escrita e margem para imprevistos |

---

## 15. Decisões em aberto

1. Incluir ou não o rascunho de questões objetivas (e as convenções para contas armadas e lápis apagado).
2. Gatilhos extras para a nova tentativa, se a falha de compilação for rara.
3. Confirmar que "RFC" = revisor com SFT.
4. Lista final das equivalências do normalizador (crescer a partir das primeiras anotações e congelar antes da avaliação).
5. Quais alunos ficam no desenvolvimento.

---

## 16. Referências

- **MathWriting** — Gervais, Fadeeva, Maksai (Google Research, 2024). arXiv:2404.10690
- **When VLMs 'Fix' Students: Identifying and Penalizing Over-Correction in the Evaluation of Multi-line Handwritten Math OCR** — Seong et al. (2026). arXiv:2604.22774 (métrica PINK, dataset FERMAT)
- **From Pixel to Precision: Enhancing HMER with Image-Level Reward** — Liu et al., CVPR 2026 (GRPO com recompensa na imagem renderizada)
- **TexOCR: Advancing Document OCR Models for Compilable Page-to-LaTeX Reconstruction** — ACL 2026 (SFT + RLVR com GRPO). github.com/QDRhhhh/TexOCR
- **Table2LaTeX-RL** — arXiv:2509.17589 (recompensa dupla: código + imagem)
- **Translating Math Formula Images to LaTeX Sequences Using Deep Neural Networks with Sequence-level Training** — arXiv:1908.11415 (policy gradient + BLEU, *exposure bias*)
- **VEHME: A Vision-Language Model for Evaluating Handwritten Mathematics Expressions** — EMNLP 2025, arXiv:2510.22798 (SFT + GRPO para correção)
- **DeepSeekMath** — Shao et al., 2024 (origem do GRPO)
- **Uni-MuMER** — arXiv:2505.23566 (fine-tuning do Qwen2.5-VL-3B para HMER)
- **Evaluating AI Grading on Real-World Handwritten College Mathematics** — arXiv:2603.00895
- **Automated Grading of Handwritten Mathematics Using Vision-Capable LLMs** — Levine et al., arXiv:2605.19043
- **OCRia-1 Technical Report** — LlamaIndex, arXiv:2611.00092 (SFT + RLVR para parsing de documentos)
