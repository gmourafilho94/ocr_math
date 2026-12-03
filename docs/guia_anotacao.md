# Guia de anotação — versão 2

> Versionado. Quando uma regra mudar: suba a versão, registre a mudança no fim deste arquivo e
> **reanote as amostras anteriores** (campo `versao_guia` do manifesto).

**Princípio:** transcrever **o que está escrito**, não o que deveria estar escrito.

- **Notação pode ser normalizada**: formas diferentes do mesmo significado (`\overrightarrow` → `\vec`, `\over` → `\frac`). O `normalizador.py` desfaz essas diferenças nos dois lados antes de comparar.
- **Conteúdo nunca**: sinais, números e passos ficam como o aluno escreveu, **com os erros**.

## 1. Caixas no Label Studio

Interface em `ferramentas/label_studio.xml`.

| Rótulo | Uso |
|---|---|
| `resposta` | Uma caixa por **região contínua** de resposta. Dividir só quando o conteúdo está fisicamente em outro lugar (outra área ou outra página). Nunca partir uma linha ao meio para desviar de marcas do professor. |
| `conta_complementar` | Contas auxiliares (ex.: contas armadas), com o `questao` a que pertencem. **Fora** da resposta: viram recorte próprio, depois dos de resposta. **Dentro** da caixa da resposta da mesma questão: não viram recorte (já estão no da resposta; seriam transcritas duas vezes); ficam em `regioes_internas` no manifesto. A caixa da resposta deve conter a conta inteira (o script avisa se a conta passar da borda ou cair na resposta de outra questão). |
| `pergunta` | Uma caixa por item. |
| `enunciado` | Enunciado compartilhado pelos itens (`Q5`). |

- Campo `questao` em **toda** caixa: `Q5` para o enunciado compartilhado; `Q5a`, `Q5b`… para pergunta e resposta; `Q3` para questão sem itens. Subitens numerados como na prova (`Q1.1`, `Q1.2`) também valem. Confirmar com **Enter** (os campos por região ficam abaixo da imagem).
- Marcas do professor dentro da caixa: deixar e marcar `tem_marca_professor`. Não pintar de branco.
- **Questão objetiva (múltipla escolha) com cálculo**: enunciado + alternativas numa caixa `pergunta` (ou `enunciado`, se compartilhado por itens), com a opção `questao_objetiva` marcada em qualquer caixa da questão (basta uma). As contas do aluno, inclusive no verso, são caixas `resposta` com o `questao` da questão (não `conta_complementar`: são a própria resposta). O X na alternativa não é transcrito.
- Objetiva **só com o X**, sem conta: não anotar nada. Contas soltas sem como saber a que questão pertencem: não anotar.
- Item com `pergunta` e sem `resposta` = **em branco** (registrado no manifesto, não vira amostra).
- Clicar em Submit/Update antes de exportar; apagar anotações antigas (senão o export traz duplicadas).
- Arquivos das páginas: `P04_pag3.jpg` (prova com dois dígitos, página a partir de 1). O `pdfimages` numera a partir de 000: conferir visualmente ao renomear.

## 2. Transcrição (`dataset/rotulos/<amostra_id>.tex`)

| Elemento | Convenção |
|---|---|
| Ambiente | `align*`, uma linha lógica por `\\`, sem `&` |
| Vetores | `\vec{AB}` |
| Componentes | `\langle a, b, c \rangle` |
| Versores | `\hat{\imath}`, `\hat{\jmath}`, `\hat{k}` |
| Frações | `\frac{}{}` |
| Norma | `\| \cdot \|` |
| Texto em português | `\text{...}` |
| Unidades | exatamente como escritas (ex.: `\text{u.a}`) |
| Marcador de item escrito pelo aluno | incluir (ex.: `\text{a)}`) |
| Determinante pela regra de Sarrus | números como escritos, inclusive as colunas repetidas: `\left| \begin{array}{ccc\|cc} … \end{array} \right.`; barra da direita só se desenhada; **omitir as diagonais**; marcar `tem_anotacao_grafica` |
| Trecho riscado | omitido; número da linha em `linhas_com_rasura` |
| Rabiscos sem relação | omitidos; `tem_ruido` |
| Desenho que faz parte da resposta | `\text{[figura]}`; `tem_figura` |
| Trecho ilegível | `\text{[ilegível]}`, sem adivinhar |
| Marca do professor | nunca transcrita; `tem_marca_professor` |
| Conta armada (multiplicação, soma em coluna) | `\begin{array}{r} 36 \\ 36 \\ \hline 216 \\ 108 \\ \hline 1296 \end{array}`, uma linha lógica; algarismos de "vai um" omitidos; sinal de operação só se escrito |
| Fatoração / divisão em chave | `\begin{array}{r\|l} 1200 & 2 \\ 600 & 2 \\ … \\ 1 & \end{array}`; divisão: `\begin{array}{r\|l} 1568 & 98 \\ \cline{2-2} 582 & 16 \end{array}` |
| Cancelamento (traço sobre números que se simplificam) | números transcritos normalmente; `tem_anotacao_grafica` (não é rasura) |
| Lápis apagado (vestígio fraco) | omitido, como o trecho riscado |

`[ilegível]` e `[figura]` vão **dentro de `\text{}`**: fora dele, compilam mas viram letras de variável em itálico, e o mesmo marcador apareceria de dois jeitos nos rótulos e nas saídas (o `validador.py` avisa).

Só LaTeX padrão (amsmath, amssymb), sem macros próprias. **Todo rótulo precisa compilar:**

```bash
python validador.py dataset/rotulos/*.tex
```

### Ordem / linearização

- O rótulo segue **o direcionamento do raciocínio** do aluno.
- Desempate quando o fluxo não estiver claro: por blocos, de cima para baixo dentro do bloco, blocos da esquerda para a direita.
- "Uma linha da folha = uma linha do LaTeX" **não** vale em layouts em colunas: marcar `layout_colunas`.
- Ordem impossível de determinar: `ordem_ambigua: true` (a métrica de ordem exclui a amostra).
- Resposta partida: a ordem dos recortes no manifesto é a ordem de leitura. O script ordena por (página, y, x); se a ordem real for outra, edite `recortes`/`regioes` e marque `ordem_manual: true`.

## 3. Manifesto (`dataset/manifesto.jsonl`)

Gerado por `preparar_dataset.py`; uma linha por item. Campos **derivados das caixas** (recalculados a cada execução): `amostra_id`, `prova_id`, `aluno_id`, `materia`, `split`, `questao`, `item`, `recortes`, `regioes`, `n_imagens`, `n_complementares`, `foto_original`, `contexto`, `regioes_internas`, `tem_marca_professor`, `questao_objetiva`, `em_branco`, `rotulo`, `n_linhas`.

Campos **do anotador** (preservados):

| Campo | Conteúdo |
|---|---|
| `enunciado` | texto do enunciado + pergunta (transcrito dos recortes em `dataset/contexto/`) |
| `linhas_complementares` | números das linhas (a partir de 1) que vieram de contas complementares, de fora ou de dentro da resposta |
| `erros_aluno` | **passada do corretor**: lista de `{"linha": n, "escrito": "...", "correto": "..."}` |
| `linhas_com_erro` | números das linhas com erro do aluno (derivável de `erros_aluno`) |
| `linhas_com_rasura` | números das linhas onde havia trecho riscado |
| `tem_ruido`, `tem_figura`, `tem_anotacao_grafica`, `layout_colunas`, `ordem_ambigua` | booleanos |
| `descartada`, `motivo` | amostra fora da avaliação e por quê |
| `pre_anotado` | quem fez a primeira versão (ex.: `claude`); vazio se transcrita do zero |
| `versao_guia`, `data_anotacao`, `observacoes` | controle |

### `erros_aluno`: como registrar um erro

Para cada erro do aluno, anote o trecho **como escrito** e, se der, o trecho **como seria o certo**, em LaTeX, com contexto suficiente para não aparecer por acaso em outro lugar da linha:

```json
{"linha": 7, "escrito": "\\langle -2, 4", "correto": "\\langle 2, 4"}
```

O `avaliar.py` olha a linha emparelhada na saída do modelo: contém o `escrito` → **preservado**; contém o `correto` e não o `escrito` → **sobrecorrigido**; nenhum dos dois → **outro** (erro de leitura). Um trecho curto demais (`"2"`) aparece por acaso e mascara a sobrecorreção.

## 4. Fluxo e controles de qualidade

1. Caixas no Label Studio (~3 min por página).
2. Export JSON + páginas anonimizadas → `preparar_dataset.py` → recortes e manifesto.
3. Pré-anotação (Claude) dos `.tex`, **sem** `erros_aluno`. Registrar `pre_anotado: claude`. **Nunca pré-anotar o teste com o Qwen.**
4. Validação humana: `python ferramentas/folha_revisao.py P04` gera `dataset/revisao/P04.pdf` (recorte + rótulo compilado com linhas numeradas + observações); divergências apontadas por amostra e linha.
5. **Passada do corretor**, separada: preencher `erros_aluno` e confirmar que cada erro está preservado no rótulo.

- **Viés da pré-anotação (10%)**: sortear de antemão (ex.: uma por prova) e transcrever do zero **antes** de ver a versão do Claude. Reportar correções médias e erros do aluno sobrecorrigidos pela pré-anotação.
- **Consistência**: reanotar 10–15% alguns dias depois.

## Histórico

- **v2 (03/12/2026)**: convenções de conta armada, fatoração, divisão, cancelamento e lápis apagado (P04); questões objetivas com cálculo entram no dataset (`questao_objetiva`, relatadas como subgrupo); alternativas são contexto. Não muda a transcrição: amostras da v1 não precisam ser refeitas.
- **v1 (01/12/2026)**: convenções do piloto (P04_Q5a); `[ilegível]`/`[figura]` dentro de `\text{}` (padronização); campo `erros_aluno` com trechos escrito/correto.
