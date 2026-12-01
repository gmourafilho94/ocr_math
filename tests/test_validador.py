from validador import checar_formato, compilar, fidelidade, nota


def test_compila(motor):
    assert compilar(r"\begin{align*} x = \frac{1}{2} \end{align*}", motor).ok


def test_nao_compila_com_mensagem(motor):
    c = compilar(r"\begin{align*} x = \frac{1}{2 \end{align*}", motor)
    assert not c.ok and c.erro


def test_fidelidade():
    f = fidelidade(r"\begin{align*} x = 1 \end{align*}", r"\begin{align*} x = 1 \end{align*}")
    assert f["exato"] and f["cer"] == 0
    f = fidelidade(r"x = 7", r"x = 1")
    assert not f["exato"] and f["dist"] == 1 and abs(f["cer"] - 1 / 3) < 1e-9


def test_nota(motor):
    assert nota(r"\frac{1}{", "x", motor) == 0.0
    assert nota("x = 1", "x = 1", motor) == 1.0


def test_formato():
    assert "sem ambiente align*" in checar_formato("x = 1")
    assert checar_formato(r"\begin{align*} \text{[ilegível]} \end{align*}") == []
