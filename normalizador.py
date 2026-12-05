"""Tokenização e normalização de LaTeX, aplicadas IGUALMENTE a rótulos e saídas.

O normalizador só desfaz diferenças de NOTAÇÃO (formas diferentes do mesmo significado).
Ele nunca mexe em CONTEÚDO (sinais, números, passos) nem dentro de \\text{...}.

    tokenizar(latex)           -> lista de tokens brutos
    linhas(latex)              -> lista de linhas (cada uma, lista de tokens brutos)
    normalizar_linhas(latex)   -> lista de linhas normalizadas (listas de tokens)
    normalizar(latex)          -> tokens do bloco inteiro, linhas separadas por '\\\\'

A lista de equivalências cresce a partir das primeiras anotações e é CONGELADA antes da
avaliação final (versão em VERSAO_NORMALIZADOR, gravada nos relatórios).
"""

import re

VERSAO_NORMALIZADOR = "2"

# \begin{nome} e \end{nome} viram um token só; depois comandos (\frac, \alpha*), símbolos
# escapados (\\, \{, \,) e qualquer caractere que não seja espaço.
_TOKEN = re.compile(r"\\(?:begin|end)\{[^}]*\}|\\[a-zA-Z]+\*?|\\.|\S", re.S)

# ambientes que envolvem o bloco todo: são removidos (o \\ vira separador de linha)
AMBIENTES_EXTERNOS = {"align", "align*", "aligned", "gather", "gather*", "equation",
                      "equation*", "split", "multline", "multline*", "flalign*", "alignat*"}

# sinônimos exatos de notação (token -> token)
SINONIMOS = {
    r"\overrightarrow": r"\vec",
    r"\dfrac": r"\frac",
    r"\tfrac": r"\frac",
    r"\le": r"\leq",
    r"\ge": r"\geq",
    r"\ne": r"\neq",
    r"\to": r"\rightarrow",
    r"\gets": r"\leftarrow",
    r"\dots": r"\ldots",
    r"\lvert": "|",
    r"\rvert": "|",
    r"\vert": "|",
    r"\lVert": r"\|",
    r"\rVert": r"\|",
    r"\Vert": r"\|",
    r"\textrm": r"\text",
    r"\mbox": r"\text",
    r"\varnothing": r"\emptyset",   # v2: o mesmo ∅ em duas grafias
}

# espaçamento: não é conteúdo
ESPACOS = {r"\,", r"\;", r"\:", r"\!", r"\ ", r"\quad", r"\qquad", "~", r"\enspace",
           r"\thinspace", r"\medspace", r"\thickspace", r"\hfill"}

# delimitadores de tamanho: \left( x \right) == ( x )
TAMANHOS = {r"\left", r"\right", r"\middle", r"\big", r"\Big", r"\bigg", r"\Bigg",
            r"\bigl", r"\bigr", r"\Bigl", r"\Bigr", r"\biggl", r"\biggr", r"\Biggl", r"\Biggr",
            r"\bigm", r"\Bigm"}

# comandos cujo conteúdo é texto: copiado sem nenhuma normalização
COMANDOS_TEXTO = {r"\text", r"\textbf", r"\textit", r"\textrm", r"\mbox", r"\textnormal"}

# comandos com argumentos obrigatórios: \frac12 == \frac{1}{2}, \vec v == \vec{v}
ARIDADE = {r"\frac": 2, r"\sqrt": 1, r"\vec": 1, r"\hat": 1, r"\bar": 1, r"\overline": 1,
           r"\underline": 1, r"\tilde": 1, r"\dot": 1, r"\ddot": 1, r"\mathbf": 1,
           r"\mathrm": 1, r"\boldsymbol": 1, r"\binom": 2}

# versores: \hat{i} == \hat{\imath}
VERSORES = {"i": r"\imath", "j": r"\jmath"}


def tokenizar(latex: str) -> list[str]:
    """Tokens LaTeX. Espaços não viram token (também dentro de \\text)."""
    latex = re.sub(r"(?<!\\)%[^\n]*", "", latex)  # comentários
    return _TOKEN.findall(latex)


def _remover_externo(toks: list[str]) -> list[str]:
    """Tira o ambiente externo (align* etc.) e delimitadores $, $$, \\[ \\]."""
    out = []
    for t in toks:
        m = re.fullmatch(r"\\(begin|end)\{([^}]*)\}", t)
        if m and m.group(2) in AMBIENTES_EXTERNOS:
            continue
        if t in ("$", r"\[", r"\]"):
            continue
        out.append(t)
    return out


def linhas(latex: str, manter_alinhamento: bool = False) -> list[list[str]]:
    """Divide o bloco em linhas lógicas nos '\\\\' de nível zero.

    '\\\\' dentro de um ambiente interno (array, matrix, cases) ou entre chaves não divide:
    o determinante de Sarrus fica inteiro numa linha só.

    manter_alinhamento=True deixa o '&' de nível zero no lugar (as linhas continuam as mesmas,
    na mesma ordem): a régua de sobrecorreção usa isso para saber onde uma coluna termina.
    """
    toks = _remover_externo(tokenizar(latex))
    res, atual, prof_env, prof_chave = [], [], 0, 0
    for t in toks:
        if t.startswith(r"\begin{"):
            prof_env += 1
        elif t.startswith(r"\end{"):
            prof_env -= 1
        elif t == "{":
            prof_chave += 1
        elif t == "}":
            prof_chave -= 1
        if t == "\\\\" and prof_env == 0 and prof_chave == 0:
            res.append(atual)
            atual = []
            continue
        atual.append(t)
    res.append(atual)
    # '&' de alinhamento no nível zero não é conteúdo (dentro de array é separador de coluna)
    return [l if manter_alinhamento else _tirar_alinhamento(l) for l in res if _tirar_alinhamento(l)]


def _tirar_alinhamento(toks: list[str]) -> list[str]:
    out, prof = [], 0
    for t in toks:
        if t.startswith(r"\begin{"):
            prof += 1
        elif t.startswith(r"\end{"):
            prof -= 1
        if t == "&" and prof == 0:
            continue
        out.append(t)
    return out


def _fim_grupo(toks: list[str], i: int) -> int:
    """toks[i] == '{' -> índice do '}' correspondente (ou len-1 se desbalanceado)."""
    prof = 0
    for j in range(i, len(toks)):
        if toks[j] == "{":
            prof += 1
        elif toks[j] == "}":
            prof -= 1
            if prof == 0:
                return j
    return len(toks) - 1


def _argumento(toks: list[str], i: int) -> tuple[list[str], int]:
    """Lê um argumento a partir de i: grupo {…} ou token único. Devolve (tokens do arg, próximo i)."""
    if i >= len(toks):
        return [], i
    if toks[i] == "{":
        j = _fim_grupo(toks, i)
        return toks[i + 1:j], j + 1
    return [toks[i]], i + 1


def _over_para_frac(toks: list[str]) -> list[str]:
    r"""{a \over b} -> \frac{a}{b}. \over fora de um grupo fica como está (raro)."""
    while r"\over" in toks:
        k = toks.index(r"\over")
        ini, prof = None, 0
        for j in range(k - 1, -1, -1):
            if toks[j] == "}":
                prof += 1
            elif toks[j] == "{":
                if prof == 0:
                    ini = j
                    break
                prof -= 1
        if ini is None:
            break
        fim = _fim_grupo(toks, ini)
        toks = toks[:ini] + [r"\frac", "{", *toks[ini + 1:k], "}", "{", *toks[k + 1:fim], "}"] + toks[fim + 1:]
    return toks


def normalizar_tokens(toks: list[str]) -> list[str]:
    toks = _over_para_frac(list(toks))
    out, i = [], 0
    while i < len(toks):
        t = SINONIMOS.get(toks[i], toks[i])
        if t in COMANDOS_TEXTO:
            arg, i = _argumento(toks, i + 1)
            out += [r"\text", "{", *arg, "}"]
            continue
        if t == "{" and toks[i + 1:i + 3] == [",", "}"]:  # v2: {,} é a vírgula decimal sem espaço
            out.append(",")
            i += 3
            continue
        if t in (r"\boxed", r"\fbox"):  # v2: moldura de destaque não é conteúdo
            arg, i = _argumento(toks, i + 1)
            out += normalizar_tokens(arg)
            continue
        if t in ESPACOS:
            i += 1
            continue
        if t in TAMANHOS:
            i += 1
            if i < len(toks) and toks[i] == ".":  # \right. e \left. não desenham nada
                i += 1
            continue
        if t in ("^", "_"):
            arg, i = _argumento(toks, i + 1)
            out += [t, "{", *normalizar_tokens(arg), "}"]
            continue
        if t == r"\sqrt" and i + 1 < len(toks) and toks[i + 1] == "[":
            j = toks.index("]", i + 1) if "]" in toks[i + 1:] else i + 1
            out += [t, "[", *normalizar_tokens(toks[i + 2:j]), "]"]
            i = j + 1
            arg, i = _argumento(toks, i)
            out += ["{", *normalizar_tokens(arg), "}"]
            continue
        if t in ARIDADE:
            out.append(t)
            i += 1
            for _ in range(ARIDADE[t]):
                arg, i = _argumento(toks, i)
                if t == r"\hat" and len(arg) == 1 and arg[0] in VERSORES:
                    arg = [VERSORES[arg[0]]]
                out += ["{", *normalizar_tokens(arg), "}"]
            continue
        out.append(t)
        i += 1
    return out


def normalizar_linhas(latex: str, manter_alinhamento: bool = False) -> list[list[str]]:
    """Linhas normalizadas. Com manter_alinhamento=True, a linha k é a mesma linha k da chamada
    sem ele, só que com os '&' de nível zero no lugar."""
    pares = [(normalizar_tokens(l), normalizar_tokens(a))
             for l, a in zip(linhas(latex), linhas(latex, manter_alinhamento=True))]
    return [a if manter_alinhamento else n for n, a in pares if n]


def normalizar(latex: str) -> list[str]:
    """Tokens normalizados do bloco inteiro, com '\\\\' entre as linhas."""
    out = []
    for k, l in enumerate(normalizar_linhas(latex)):
        if k:
            out.append("\\\\")
        out += l
    return out


def texto(tokens: list[str]) -> str:
    """Forma legível de uma lista de tokens (para relatórios)."""
    return " ".join(tokens)


if __name__ == "__main__":
    import sys
    src = open(sys.argv[1], encoding="utf-8").read() if len(sys.argv) > 1 else sys.stdin.read()
    for n, l in enumerate(normalizar_linhas(src), 1):
        print(f"{n:3d}  {texto(l)}")
