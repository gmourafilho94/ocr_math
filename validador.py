"""Validador: o JUIZ do projeto (código, sem IA).

    compilar(latex)               -> Compilacao(ok, erro): o LaTeX compila?
    fidelidade(saida, referencia) -> dict com distância de edição por tokens, CER e acerto exato
    nota(saida, referencia)       -> recompensa do Trabalho 2: 0 se não compila, senão 1 - CER (mín. 0)

Motores de compilação:
    pdflatex (padrão)  documento mínimo com amsmath/amssymb; a mensagem de erro do log volta
                       ao leitor na nova tentativa (pipeline 2). Precisa de pdflatex no PATH.
    katex              mais rápido e sem TeX instalado; precisa de node e de
                       `npm install` em ferramentas/ (ver ferramentas/katex_validar.mjs).

A definição oficial de "compila" do trabalho é a do pdflatex; o motor usado fica gravado
em todos os registros.

Uso na linha de comando (checa se TODOS os rótulos compilam; rótulo que não compila é erro
de anotação):
    python validador.py dataset/rotulos/*.tex
    python validador.py --motor katex dataset/rotulos/*.tex
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from normalizador import normalizar, VERSAO_NORMALIZADOR

RAIZ = Path(__file__).resolve().parent

PREAMBULO = r"""\documentclass{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\begin{document}
"""
FIM = "\n\\end{document}\n"


@dataclass
class Compilacao:
    ok: bool
    erro: str = ""       # mensagem curta, pronta para voltar ao leitor
    motor: str = ""


def motor_padrao() -> str:
    return "pdflatex" if shutil.which("pdflatex") else "katex"


# ------------------------------------------------------------------ compilação

def _erro_do_log(log: str, deslocamento: int) -> str:
    """Primeira mensagem '! ...' do log do pdflatex, com a linha (no bloco do usuário)."""
    linhas = log.splitlines()
    for k, l in enumerate(linhas):
        if l.startswith("!"):
            msg = [l[1:].strip()]
            for m in linhas[k + 1:k + 8]:
                r = re.match(r"l\.(\d+)\s?(.*)", m)
                if r:
                    n = int(r.group(1)) - deslocamento
                    msg.append(f"(linha {n} do bloco, perto de: {r.group(2).strip()[-40:]})")
                    break
            return " ".join(msg)
    return "falha de compilação sem mensagem '!' no log"


def compilar_pdflatex(latex: str, timeout: int = 60) -> Compilacao:
    if not shutil.which("pdflatex"):
        raise RuntimeError("pdflatex não encontrado no PATH (use --motor katex ou instale o TeX)")
    with tempfile.TemporaryDirectory() as d:
        Path(d, "a.tex").write_text(PREAMBULO + latex.strip() + FIM, encoding="utf-8")
        try:
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                            "-no-shell-escape", "a.tex"], cwd=d, capture_output=True,
                           timeout=timeout)
        except subprocess.TimeoutExpired:
            return Compilacao(False, f"tempo esgotado ({timeout} s) na compilação", "pdflatex")
        log = Path(d, "a.log").read_text(encoding="utf-8", errors="replace") if Path(d, "a.log").exists() else ""
        if Path(d, "a.pdf").exists() and "\n!" not in log:
            return Compilacao(True, "", "pdflatex")
        return Compilacao(False, _erro_do_log(log, PREAMBULO.count("\n")), "pdflatex")


def compilar_katex_lote(latexes: list[str]) -> list[Compilacao]:
    script = RAIZ / "ferramentas" / "katex_validar.mjs"
    if not (RAIZ / "ferramentas" / "node_modules" / "katex").exists():
        raise RuntimeError("KaTeX não instalado: rode `npm install` em ferramentas/")
    r = subprocess.run(["node", str(script)], input=json.dumps(latexes), capture_output=True,
                       text=True, check=True)
    return [Compilacao(x["ok"], x.get("erro", ""), "katex") for x in json.loads(r.stdout)]


def compilar(latex: str, motor: str | None = None) -> Compilacao:
    motor = motor or motor_padrao()
    if motor == "pdflatex":
        return compilar_pdflatex(latex)
    if motor == "katex":
        return compilar_katex_lote([latex])[0]
    raise ValueError(f"motor desconhecido: {motor}")


def checar_formato(latex: str) -> list[str]:
    """Avisos de formato (não impedem a compilação, mas fogem do guia de anotação)."""
    avisos = []
    if not re.search(r"\\begin\{align\*\}", latex):
        avisos.append("sem ambiente align*")
    fora_texto = re.sub(r"\\text\{[^{}]*\}", "", latex)
    for marca in ("[ilegível]", "[figura]"):
        if marca in fora_texto:
            avisos.append(f"{marca} fora de \\text{{}}")
    return avisos


# ------------------------------------------------------------------ fidelidade

def distancia_edicao(a: list, b: list) -> int:
    """Levenshtein entre sequências de tokens."""
    if len(a) < len(b):
        a, b = b, a
    ant = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        atual = [i]
        for j, y in enumerate(b, 1):
            atual.append(min(ant[j] + 1, atual[j - 1] + 1, ant[j - 1] + (x != y)))
        ant = atual
    return ant[-1]


def fidelidade(saida: str, referencia: str) -> dict:
    """Bloco inteiro, após normalizar os dois lados: CER por tokens e acerto exato (ExpRate)."""
    s, r = normalizar(saida), normalizar(referencia)
    d = distancia_edicao(s, r)
    return {"dist": d, "n_ref": len(r), "n_saida": len(s),
            "cer": d / max(len(r), 1), "exato": s == r}


def nota(saida: str, referencia: str, motor: str | None = None) -> float:
    """Recompensa (Trabalho 2). Portão de compilação; depois 1 - CER, nunca negativa.
    Mede fidelidade ao rótulo, nunca correção matemática."""
    if not compilar(saida, motor).ok:
        return 0.0
    return max(0.0, 1.0 - fidelidade(saida, referencia)["cer"])


# ------------------------------------------------------------------ linha de comando

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arquivos", nargs="+", type=Path)
    ap.add_argument("--motor", choices=["pdflatex", "katex"], default=None)
    a = ap.parse_args()
    motor = a.motor or motor_padrao()
    textos = [p.read_text(encoding="utf-8") for p in a.arquivos]
    if motor == "katex":
        res = compilar_katex_lote(textos)
    else:
        res = [compilar_pdflatex(t) for t in textos]
    falhas = 0
    for p, t, c in zip(a.arquivos, textos, res):
        avisos = checar_formato(t)
        if not c.ok:
            falhas += 1
            print(f"FALHA  {p}: {c.erro}")
        elif avisos:
            print(f"AVISO  {p}: {'; '.join(avisos)}")
    print(f"{len(res) - falhas}/{len(res)} compilam ({motor}, normalizador v{VERSAO_NORMALIZADOR})")
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()
