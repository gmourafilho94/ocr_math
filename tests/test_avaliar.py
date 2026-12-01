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
