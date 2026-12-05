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
