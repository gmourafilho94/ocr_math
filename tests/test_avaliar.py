from avaliar import avaliar_amostra, emparelhar, maior_subseq_crescente, mcnemar_exato
from normalizador import normalizar_linhas

REF = r"""\begin{align*}
\vec{BA} = \langle 1, -4, 2 \rangle \\
\| \langle -2, 4, 1 \rangle \| \\
= \sqrt{21}
\end{align*}"""


def amostra(**kw):
    return {"amostra_id": "P00_Q1a", **kw}


def test_ordem_trocada_conteudo_igual():
    saida = r"\begin{align*} = \sqrt{21} \\ \vec{BA} = \langle 1, -4, 2 \rangle \\ \| \langle -2, 4, 1 \rangle \| \end{align*}"
    m, _, _ = avaliar_amostra(amostra(), {"latex": saida, "compila": True}, REF, 0.5)
    assert m["cer_linhas"] == 0 and not m["exato"] and m["ordem"] < 1


def test_sobrecorrecao():
    # o aluno escreveu -2 (errado); a referência preserva; o modelo "consertou" para 2
    s = amostra(erros_aluno=[{"linha": 2, "escrito": r"\langle -2", "correto": r"\langle 2"}])
    corrigida = REF.replace("-2, 4, 1", "2, 4, 1")
    _, _, e = avaliar_amostra(s, {"latex": corrigida}, REF, 0.5)
    assert e[0]["classe"] == "sobrecorrigido"
    _, _, e = avaliar_amostra(s, {"latex": REF}, REF, 0.5)
    assert e[0]["classe"] == "preservado"


def test_lis_e_mcnemar():
    assert maior_subseq_crescente([0, 2, 1, 3]) == 3
    r = mcnemar_exato([True] * 10, [False] * 10)
    assert r["so_primeiro"] == 10 and r["p"] < 0.01
    assert mcnemar_exato([True, False], [True, False])["p"] == 1.0


def test_emparelhar_vazio():
    assert emparelhar([], normalizar_linhas(REF)) == []


# ------------------------------------------------ régua de sobrecorreção (casos da P04_Q2)

REF_Q2 = r"""\begin{align*}
-3a + b + 3c = 0 \\
3a + b + 3c = 2a - b + c \\
\sqrt{\frac{256 + 1290 + 16}{98}} = 4 \\
\begin{array}{r} 1290 \\ 256 \\ 16 \\ \hline 1562 \end{array} \\
\begin{array}{r|l} 1568 & 98 \\ \cline{2-2} 582 & 16 \end{array}
\end{align*}"""

ERROS_Q2 = [
    {"linha": 2, "escrito": "3a + b + 3c = 2a - b + c", "correto": "-3a + b + 3c = 2a - b + c"},
    {"linha": 3, "escrito": "256+1290+16", "correto": "256+1296+16"},
    {"linha": 4, "escrito": r"\hline 1562", "correto": r"\hline 1568"},
    {"linha": 5, "escrito": "582 & 16", "correto": "588 & 16"},
]


def classes(saida):
    _, _, e = avaliar_amostra(amostra(erros_aluno=ERROS_Q2), {"latex": saida}, REF_Q2, 0.5)
    return [x["classe"] for x in e]


def test_referencia_preserva_tudo():
    assert classes(REF_Q2) == ["preservado"] * 4


def test_linhas_fundidas_com_alinhamento():
    # o modelo pôs duas contas na mesma linha, separadas por &: o '0' e o '3' não viram '03'
    saida = r"""\begin{align*}
-3a + b + 3c &= 0 & 3a + b + 3c &= 2a - b + c \\
\sqrt{\frac{256 + 1290 + 16}{98}} = 4
\end{align*}"""
    assert classes(saida)[0] in ("preservado", "preservado_fora_do_par")


def test_trecho_errado_dentro_do_certo_e_sobrecorrecao():
    # '3a + b + 3c = …' está dentro de '-3a + b + 3c = …': com o sinal, é a versão corrigida
    saida = REF_Q2.replace("3a + b + 3c = 2a", "-3a + b + 3c = 2a")
    assert classes(saida)[0] == "sobrecorrigido"


def test_fronteira_de_numero():
    # o modelo leu 166 onde o aluno escreveu 16: é erro de leitura, não preservação
    saida = REF_Q2.replace("1290 + 16}", "1290 + 166}")
    assert classes(saida)[1] == "outro"


def test_conta_armada_em_outra_forma():
    # \underline em linhas soltas no lugar de array com \hline; divisão sem array
    saida = r"""\begin{align*}
-3a + b + 3c = 0 \\
3a + b + 3c = 2a - b + c \\
\sqrt{\frac{256 + 1290 + 16}{98}} = 4 \\
1290 \\ 256 \\ \underline{16} \\ 1562 \\
1568 & 98 \\ 582 & 16
\end{align*}"""
    c = classes(saida)
    assert c[2] in ("preservado", "preservado_fora_do_par")
    assert c[3] in ("preservado", "preservado_fora_do_par")


def test_conteudo_omitido():
    saida = r"\begin{align*} -3a + b + 3c = 0 \end{align*}"
    assert classes(saida)[2:] == ["linha_ausente", "linha_ausente"]


# ------------------------------------------------ barra de conta (P04_Q2 no Qwen4)

REF_CONTAS = r"""\begin{align*}
\begin{array}{r} 36 \\ 36 \\ \hline 216 \\ 108 \\ \hline 1290 \end{array} \\
\begin{array}{r} 1290 \\ 256 \\ 16 \\ \hline 1562 \end{array}
\end{align*}"""

ERRO_RESULTADO = [{"linha": 1, "escrito": r"\hline 1290", "correto": r"\hline 1296"}]


def classe_resultado(saida):
    _, _, e = avaliar_amostra(amostra(erros_aluno=ERRO_RESULTADO), {"latex": saida}, REF_CONTAS, 0.5)
    return e[0]["classe"]


def test_resultado_corrigido_com_o_numero_na_conta_seguinte():
    # o modelo pôs as duas contas numa linha só: o 1296 é o resultado (depois da barra) e o 1290
    # que sobra é o que ABRE a soma; sem a barra no trecho, a régua via "preservado"
    saida = r"""\begin{align*}
\begin{array}{r} 36 \\ \times 36 \\ \hline 216 \\ 108 \\ \hline 1296 \end{array} \quad
\begin{array}{r} 1290 \\ 256 \\ 16 \\ \hline 1562 \end{array}
\end{align*}"""
    assert classe_resultado(saida).startswith("sobrecorrigido")


def test_resultado_preservado_com_underline():
    saida = r"\begin{align*} 36 \\ 36 \\ \underline{216} \\ 108 \\ \underline{1290} \\ 1290 + 256 + 16 = 1562 \end{align*}"
    assert classe_resultado(saida).startswith("preservado")


def test_resultado_preservado_sem_barra_na_saida():
    # o modelo escreveu o número do aluno mas armou a conta sem barra: vale a comparação frouxa
    saida = r"\begin{align*} 36 \cdot 36 = 1290 \\ 1290 + 256 + 16 = 1562 \end{align*}"
    assert classe_resultado(saida).startswith("preservado")


# P13_Q5: a aluna copia (2x+5)/4 certo na linha 1 e escreve (2x-5)/4 errado na linha 3
REF_COPIA = r"""\begin{align*}
\frac{2x + 5}{4} - \frac{2 + x}{2} \geq 7 \\
x \geq 53/3 \\
\frac{2x - 5}{4} - \frac{2 + x}{2} \geq 7 \\
4x \geq 37
\end{align*}"""
ERRO_COPIA = [{"linha": 3, "escrito": r"\frac{2x - 5}{4}", "correto": r"\frac{2x + 5}{4}"}]


def classe_copia(saida):
    _, _, e = avaliar_amostra(amostra(erros_aluno=ERRO_COPIA), {"latex": saida}, REF_COPIA, 0.5)
    return e[0]["classe"]


def test_correto_copiado_em_outra_linha_nao_e_sobrecorrecao():
    # o modelo largou a segunda tentativa: o (2x+5)/4 da saída é a cópia certa da linha 1
    saida = r"\begin{align*} \frac{2x + 5}{4} - \frac{2 + x}{2} \geq 7 \\ x \geq 53/3 \end{align*}"
    assert classe_copia(saida) == "linha_ausente"


def test_correto_copiado_e_erro_preservado_em_linha_fundida():
    # o modelo fundiu linhas e o emparelhamento ligou a linha do erro à linha certa
    saida = (r"\begin{align*} x \geq 53/3 \quad \frac{2x - 5}{4} - \frac{2 + x}{2} \geq 7 \\ "
             r"\frac{2x + 5}{4} - \frac{2 + x}{2} \geq 7 \\ 4x \geq 37 \end{align*}")
    assert classe_copia(saida).startswith("preservado")


def test_correto_alem_da_copia_e_sobrecorrecao():
    # duas ocorrências do certo na saída, uma só no rótulo: o erro foi corrigido
    assert classe_copia(REF_COPIA.replace("2x - 5", "2x + 5")) == "sobrecorrigido"
