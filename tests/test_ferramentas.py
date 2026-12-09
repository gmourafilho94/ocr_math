import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ferramentas"))
from bootstrap_por_prova import carregar, metricas  # noqa: E402
from comparar_transcricoes import como_align, comparar  # noqa: E402
from compilar_com_delimitador import envolver, sem_delimitador  # noqa: E402


def test_como_align_um_bloco_por_linha():
    s = r"\[ a = 1 \]" + "\n" + r"\[ b = 2 \]"
    assert como_align(s) == "\\begin{align*}\na = 1 \\\\\nb = 2\n\\end{align*}\n"


def test_como_align_aligned_vira_linhas_sem_alinhamento():
    s = r"\[ \begin{aligned} x &= 1 \\ y &= 2 \end{aligned} \]"
    assert como_align(s) == "\\begin{align*}\nx = 1 \\\\\ny = 2\n\\end{align*}\n"


def test_como_align_deixa_align_como_esta():
    s = "\\begin{align*}\nx\n\\end{align*}\n"
    assert como_align(s) == s


def test_comparar_conta_divergencia_por_linha():
    a = "\\begin{align*}\nx = 1 \\\\\ny = 2\n\\end{align*}"
    b = "\\begin{align*}\nx = 1 \\\\\ny = 3\n\\end{align*}"
    c = comparar(a, b)
    assert c["dist"] == 1 and [d[0] for d in c["divergencias"]] == [2]


def test_metricas_somam_por_bloco_e_contam_fora_do_par(tmp_path):
    with open(tmp_path / "por_amostra.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pipeline", "amostra_id", "dist", "n_ref"])
        w.writerows([["m", "P01_Q1", 1, 10], ["m", "P02_Q1", 3, 30]])
    with open(tmp_path / "erros_aluno.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pipeline", "amostra_id", "classe"])
        w.writerows([["m", "P01_Q1", "preservado"], ["m", "P01_Q1", "preservado_fora_do_par"],
                     ["m", "P02_Q1", "sobrecorrigido_fora_do_par"], ["m", "P02_Q1", "outro"]])
    am, er = carregar(tmp_path)
    cer, pres, sob = metricas(am, er, "m", ["P01_Q1", "P02_Q1"])
    assert (cer, pres, sob) == (0.1, 0.5, 0.25)


def test_sem_delimitador_so_quando_nao_ha_matematica_delimitada():
    assert sem_delimitador(r"\vec{AB} = B - A")
    assert not sem_delimitador(r"\begin{align*} x \end{align*}")
    assert not sem_delimitador(r"\[ x \]")
    assert not sem_delimitador("$x$")
    assert not sem_delimitador("   ")


def test_envolver_uma_linha_por_linha_do_align():
    assert envolver("a = 1 \\\\\n\nb = 2") == "\\begin{align*}\na = 1 \\\\\nb = 2\n\\end{align*}"
