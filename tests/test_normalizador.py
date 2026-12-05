from normalizador import linhas, normalizar, normalizar_linhas

SARRUS = r"""\begin{align*}
\text{a)}\quad \vec{BA} = \langle 1, -4, 2 \rangle \\
\vec{BC} \times \vec{BD} = \left| \begin{array}{ccc|cc} \hat{\imath} & \hat{\jmath} \\ -1 & 0 \end{array} \right. \\
= \sqrt{4+16+1}
\end{align*}"""


def test_sarrus_nao_quebra_linha():
    assert len(linhas(SARRUS)) == 3


def test_notacao_equivalente():
    pares = [
        (r"\overrightarrow{AB}", r"\vec{AB}"),
        (r"{1 \over 2}", r"\frac{1}{2}"),
        (r"\dfrac12", r"\frac{1}{2}"),
        (r"x^2", r"x^{2}"),
        (r"\hat i + \hat{j}", r"\hat{\imath} + \hat{\jmath}"),
        (r"\left( x \right)", r"( x )"),
        (r"a \le b", r"a \leq b"),
        (r"a\,=\;b \quad", r"a = b"),
        (r"\sqrt[3]8", r"\sqrt[3]{8}"),
        (r"\lVert v \rVert", r"\| v \|"),
    ]
    for a, b in pares:
        assert normalizar(a) == normalizar(b), (a, b)


def test_conteudo_nao_muda():
    assert normalizar(r"\langle 2, 4 \rangle") != normalizar(r"\langle -2, 4 \rangle")
    assert normalizar(r"\frac{14}{15}") != normalizar(r"\frac{14}{\sqrt{15}}")


def test_texto_intocado():
    # dentro de \text nada é normalizado (nem sinônimos de comandos)
    assert normalizar(r"\text{a \le b}") == ["\\text", "{", "a", "\\le", "b", "}"]


def test_alinhamento_e_ambiente_externo():
    assert normalizar_linhas(r"\begin{align*} x &= 1 \\ &= 2 \end{align*}") == [["x", "=", "1"], ["=", "2"]]


def test_v2_vazio_e_virgula_decimal():
    from normalizador import normalizar
    assert normalizar(r"R: \varnothing") == normalizar(r"R: \emptyset")
    assert normalizar(r"3{,}875") == normalizar(r"3,875")
    assert normalizar(r"\frac{1{,}5}{2}") == normalizar(r"\frac{1,5}{2}")
    assert normalizar(r"\boxed{x = \frac{31}{8}}") == normalizar(r"x = \frac{31}{8}")
