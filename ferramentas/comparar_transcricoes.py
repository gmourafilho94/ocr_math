"""Compara duas pastas de transcrições (.tex por amostra): concordância entre anotadores.

    python ferramentas/comparar_transcricoes.py dataset/cega_humana dataset/pre_anotacao_cega
    python ferramentas/comparar_transcricoes.py A B --referencia dataset/rotulos --resumo

A é tratada como referência da distância (CER = distância de edição por tokens LaTeX normalizados /
tokens de A, no bloco inteiro, como no avaliar.py). Para cada amostra presente nas duas pastas:
compila (pdflatex), avisos de formato, CER e as linhas que divergem (emparelhamento ótimo das linhas,
o mesmo do avaliar.py). Transcrições em \\[...\\] são lidas como uma linha por bloco.

Com --resumo, só a tabela por amostra e o agregado. Nada é escrito no dataset.
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from avaliar import emparelhar  # noqa: E402
from normalizador import normalizar_linhas, texto  # noqa: E402
from validador import checar_formato, compilar, distancia_edicao  # noqa: E402


def como_align(latex: str) -> str:
    """Blocos \\[...\\] viram linhas de um align* (as linhas de um aligned solitário viram linhas)."""
    blocos = re.findall(r"\\\[(.*?)\\\]", latex, re.S)
    if not blocos:
        return latex
    linhas = []
    for b in blocos:
        m = re.search(r"\\begin\{aligned\}(.*?)\\end\{aligned\}", b, re.S)
        if m and not b.replace(m.group(0), "").strip():
            linhas += [l.replace("&", "") for l in m.group(1).split(r"\\")]
        else:
            linhas.append(b)
    linhas = [" ".join(l.split()) for l in linhas if l.strip()]
    return "\\begin{align*}\n" + " \\\\\n".join(linhas) + "\n\\end{align*}\n"


def comparar(ref: str, outra: str) -> dict:
    R, O = normalizar_linhas(ref), normalizar_linhas(outra)
    rb, ob = [t for l in R for t in l], [t for l in O for t in l]
    d = distancia_edicao(ob, rb)
    pares = emparelhar(O, R)
    par = {i: (j, dd) for i, j, dd, _ in pares}
    div = []
    for i, l in enumerate(R):
        j, dd = par.get(i, (None, len(l)))
        if dd:
            div.append((i + 1, texto(l), "" if j is None else texto(O[j])))
    usados = {j for _, j, _, _ in pares}
    extra = [(j + 1, texto(O[j])) for j in range(len(O)) if j not in usados]
    return {"dist": d, "n": len(rb), "cer": d / max(len(rb), 1), "linhas": (len(R), len(O)),
            "divergencias": div, "so_na_outra": extra}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path, help="pasta de referência da distância")
    ap.add_argument("b", type=Path)
    ap.add_argument("--resumo", action="store_true")
    a = ap.parse_args()
    ids = sorted(p.stem for p in a.a.glob("*.tex") if (a.b / p.name).exists())
    if not ids:
        raise SystemExit("nenhuma amostra nas duas pastas")
    tot_d = tot_n = exatas = 0
    print(f"| amostra | CER | dist/n | linhas A/B | compila A |\n|---|---|---|---|---|")
    detalhes = []
    for i in ids:
        ta = como_align((a.a / f"{i}.tex").read_text(encoding="utf-8"))
        tb = como_align((a.b / f"{i}.tex").read_text(encoding="utf-8"))
        c = comparar(ta, tb)
        comp = compilar(ta)
        fmt = checar_formato(ta)
        tot_d += c["dist"]; tot_n += c["n"]; exatas += c["dist"] == 0
        print(f"| {i} | {c['cer']:.1%} | {c['dist']}/{c['n']} | {c['linhas'][0]}/{c['linhas'][1]} | "
              f"{'sim' if comp.ok else 'NÃO'}{' (' + ', '.join(fmt) + ')' if fmt else ''} |")
        detalhes.append((i, c))
    print(f"\nCER agregado {tot_d / tot_n:.1%} ({tot_d}/{tot_n}); idênticas {exatas}/{len(ids)}")
    if a.resumo:
        return
    for i, c in detalhes:
        if not c["divergencias"] and not c["so_na_outra"]:
            continue
        print(f"\n=== {i}")
        for n, x, y in c["divergencias"]:
            print(f"  L{n}\n    A: {x}\n    B: {y}")
        for n, y in c["so_na_outra"]:
            print(f"  só em B, L{n}: {y}")


if __name__ == "__main__":
    main()
