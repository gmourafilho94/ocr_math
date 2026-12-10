"""Folha de revisão: para cada amostra, o recorte, o rótulo COMPILADO com as linhas numeradas e as
observações do manifesto. Serve para a validação humana apontar divergências ("Q1.1, linha 3").

Por que existe
    O rótulo é LaTeX, e conferir LaTeX cru contra uma foto é lento e deixa passar erro. Lado a lado
    com o recorte, o rótulo compilado se lê como a folha do aluno: fica fácil ver um sinal ou um
    número diferente. As linhas numeradas dão um endereço para a correção, e esse número é o
    mesmo usado em erros_aluno e linhas_complementares do manifesto, que a avaliação usa para
    achar onde está cada erro do aluno.

Como foi usado
    Fluxo de cada prova: caixas no Label Studio -> export JSON -> preparar_dataset.py (recortes e
    manifesto) -> pré-anotação dos rótulos -> este script -> revisão humana da folha -> correções
    no rótulo e no manifesto. Foram geradas 20 folhas (dataset/revisao/P01.pdf … P21.pdf), uma
    por prova, e a revisão delas fechou os rótulos do dev e do teste.

    python ferramentas/folha_revisao.py P04            -> dataset/revisao/P04.pdf
    python ferramentas/folha_revisao.py P04 P18 --saida dataset/revisao/dev.pdf

    Exemplo de correção que a folha permite: "P08 Q1.3, linha 2: falta o · depois de (−4, −8, 10)".

Só entra amostra com rótulo em dataset/rotulos/ (a amostra cega, sem rótulo, fica de fora; a pasta
pre_anotacao_cega/ nunca é lida). A numeração (1), (2)... é a das linhas lógicas do rótulo, a mesma
de linhas_complementares e erros_aluno.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from comum import RAIZ, ler_jsonl  # noqa: E402

PREAMBULO = r"""\documentclass[11pt]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb,graphicx}
\usepackage[a4paper,margin=1.5cm]{geometry}
\setlength{\parindent}{0pt}
\begin{document}
"""


def texto_simples(s: str) -> str:
    """Observação em texto LaTeX seguro (sem caracteres especiais nem Unicode fora do latin-1)."""
    s = s.encode("latin-1", "replace").decode("latin-1")
    s = re.sub(r"([#$%&_{}])", r"\\\1", s.replace("\\", "/"))
    return s.replace("~", "-").replace("^", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("provas", nargs="+")
    ap.add_argument("--dataset", type=Path, default=RAIZ / "dataset")
    ap.add_argument("--saida", type=Path)
    a = ap.parse_args()
    ds = a.dataset.resolve()
    saida = (a.saida or ds / "revisao" / f"{'_'.join(a.provas)}.pdf").resolve()
    saida.parent.mkdir(parents=True, exist_ok=True)

    corpo = []
    for s in ler_jsonl(ds / "manifesto.jsonl"):
        if s["prova_id"] not in a.provas or not s.get("rotulo") or not (ds / s["rotulo"]).exists():
            continue
        rotulo = (ds / s["rotulo"]).read_text(encoding="utf-8").replace("align*", "align")
        corpo.append(r"\section*{" + texto_simples(s["amostra_id"]) + "}")
        for k, rec in enumerate(s["recortes"], 1):
            tipo = s["regioes"][k - 1]["tipo"] if k <= len(s.get("regioes", [])) else ""
            corpo.append(r"\textit{recorte " + str(k) + " (" + texto_simples(tipo) + r")}\\")
            corpo.append(r"\includegraphics[width=\linewidth,height=0.33\textheight,keepaspectratio]{"
                         + str(ds / rec) + "}\n")
        corpo.append(r"\setcounter{equation}{0}" + "\n" + rotulo)
        if s.get("observacoes"):
            corpo.append(r"\textbf{Observações:} " + texto_simples(s["observacoes"]) + "\n")
        corpo.append(r"\clearpage")
    if not corpo:
        raise SystemExit("nenhuma amostra com rótulo para essas provas")

    with tempfile.TemporaryDirectory() as tmp:
        tex = Path(tmp) / "revisao.tex"
        tex.write_text(PREAMBULO + "\n".join(corpo) + "\n\\end{document}\n", encoding="utf-8")
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                           cwd=tmp, capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:], file=sys.stderr)
            raise SystemExit("pdflatex falhou")
        shutil.copy(Path(tmp) / "revisao.pdf", saida)
    print(f"{saida} ({len([c for c in corpo if c.startswith(chr(92) + 'section')])} amostras)")


if __name__ == "__main__":
    main()
