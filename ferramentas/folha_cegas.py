"""PDF para a transcrição às cegas: só os recortes de cada amostra cega, sem rótulo nem observações.

Por que existe
    Para medir se o rótulo é confiável, 20 amostras (4 do dev, 16 do teste, uma por prova) foram
    transcritas duas vezes de forma independente: a pré-anotação e uma transcrição humana feita
    só olhando a imagem. Para a humana ser de fato cega, quem transcreve não pode ver a
    pré-anotação nem as observações do manifesto (que contam, por exemplo, quais erros o aluno
    cometeu). Este script monta o material dessa transcrição com só o que é permitido ver.

Como foi usado
    Depois de marcar as caixas no Label Studio e gerar os recortes (preparar_dataset.py), uma
    amostra de cada prova foi sorteada como cega e a pré-anotação dela foi para
    dataset/pre_anotacao_cega/. Este script gerou dataset/revisao/cegas.pdf com as 20 amostras
    (28 recortes). A transcrição humana foi salva em dataset/cega_humana/<id>.tex e comparada
    depois com ferramentas/comparar_transcricoes.py.

    python ferramentas/folha_cegas.py                     -> dataset/revisao/cegas.pdf
    python ferramentas/folha_cegas.py --saida /tmp/x.pdf

    Exemplo de página: "P08_Q2 · teste · algebra_matricial_vetorial · salvar em
    dataset/cega_humana/P08_Q2.tex", seguido dos recortes 1, 2… da resposta.

Amostra cega = tem pré-anotação em dataset/pre_anotacao_cega/<id>.tex. Uma página por amostra: id,
split, matéria, onde salvar a transcrição (dataset/cega_humana/<id>.tex) e os recortes numerados.
A pré-anotação e o manifesto (observações) nunca entram no PDF.
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from comum import RAIZ, ler_jsonl  # noqa: E402

PREAMBULO = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage{graphicx}
\usepackage[a4paper,margin=1.5cm]{geometry}\setlength{\parindent}{0pt}
\begin{document}
{\Large\bfseries Amostras cegas (%d)}\par\medskip
Transcrever só do recorte, sem abrir \texttt{dataset/pre\_anotacao\_cega/}. Salvar em
\texttt{dataset/cega\_humana/<id>.tex} (guia de anotação) e anotar os erros do aluno (linha, escrito,
correto). Quando há mais de um recorte, a ordem de leitura é a numerada.\par\medskip
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=RAIZ / "dataset")
    ap.add_argument("--saida", type=Path)
    a = ap.parse_args()
    ds = a.dataset.resolve()
    saida = (a.saida or ds / "revisao" / "cegas.pdf").resolve()
    esc = lambda s: s.replace("_", r"\_")  # noqa: E731
    cegas = [s for s in ler_jsonl(ds / "manifesto.jsonl")
             if (ds / "pre_anotacao_cega" / f"{s['amostra_id']}.tex").exists()]
    cegas.sort(key=lambda s: (s["split"] != "dev", s["amostra_id"]))
    if not cegas:
        raise SystemExit("nenhuma amostra cega")
    corpo = []
    for i, s in enumerate(cegas, 1):
        if i > 1:
            corpo.append(r"\newpage")
        corpo.append(rf"{{\Large\bfseries {i}. {esc(s['amostra_id'])}}}\hfill "
                     rf"{esc(s['split'])} · {esc(s['materia'])}\par")
        corpo.append(rf"\texttt{{dataset/cega\_humana/{esc(s['amostra_id'])}.tex}}\par\smallskip")
        n = len(s["recortes"])
        for j, rc in enumerate(s["recortes"], 1):
            if n > 1:
                corpo.append(rf"\textit{{recorte {j} de {n}}}\par")
            corpo.append(rf"\includegraphics[width=\linewidth,height=0.8\textheight,keepaspectratio]"
                         rf"{{{ds / rc}}}\par\medskip")
    with tempfile.TemporaryDirectory() as tmp:
        tex = Path(tmp) / "cegas.tex"
        tex.write_text(PREAMBULO % len(cegas) + "\n".join(corpo) + "\n\\end{document}\n", encoding="utf-8")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                           cwd=tmp, capture_output=True, text=True, errors="replace")
        if r.returncode:
            print(r.stdout[-3000:], file=sys.stderr)
            raise SystemExit("pdflatex falhou")
        saida.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(tmp) / "cegas.pdf", saida)
    print(f"{saida} ({len(cegas)} amostras)")


if __name__ == "__main__":
    main()
