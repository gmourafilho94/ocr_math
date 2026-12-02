"""Extrai as páginas dos PDFs escaneados sem recompressão (pdfimages -j) e renomeia.

    python extrair_paginas.py PASTA_DOS_PDFS SAIDA [--pular-capa]

PASTA_DOS_PDFS: um PDF por prova, nomeado com o id da prova (P04.pdf). Fica FORA do repositório.
SAIDA: P04_pag1.jpg, P04_pag2.jpg… (página a partir de 1; o pdfimages numera a partir de 000).

Confere antes, com `pdfimages -list`, que há exatamente UMA imagem JPEG por página; se não houver,
para e avisa (aí é preciso renderizar com pdftoppm, e a resolução deixa de ser a original).

As páginas extraídas AINDA TÊM nome e matrícula: anonimize (retângulo preto sólido, imagem
achatada) ou descarte a capa (--pular-capa, se a identificação estiver só nela) antes de
copiar para dataset/originais/.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def listar(pdf: Path) -> tuple[list[dict], str]:
    r = subprocess.run(["pdfimages", "-list", str(pdf)], capture_output=True, text=True, check=True)
    imgs = []
    for linha in r.stdout.splitlines()[2:]:
        c = linha.split()
        if len(c) >= 14:
            imgs.append({"pagina": int(c[0]), "tipo": c[2], "enc": c[8], "x_ppi": c[12], "y_ppi": c[13]})
    return imgs, r.stderr.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdfs", type=Path)
    ap.add_argument("saida", type=Path)
    ap.add_argument("--pular-capa", action="store_true", help="não extrai a página 1")
    a = ap.parse_args()
    a.saida.mkdir(parents=True, exist_ok=True)
    ok = True
    for pdf in sorted(a.pdfs.glob("*.pdf")):
        prova = pdf.stem.upper()
        if not re.fullmatch(r"P\d+", prova):
            print(f"pulando {pdf.name}: nome deveria ser o id da prova (P04.pdf)")
            continue
        imgs, avisos = listar(pdf)
        if avisos:
            print(f"AVISO {pdf.name}: o pdfimages reclamou da estrutura do PDF "
                  f"({len(avisos.splitlines())} mensagens, ex.: {avisos.splitlines()[0]})")
            ok = False
        paginas = [i["pagina"] for i in imgs if i["tipo"] == "image"]
        if len(paginas) != len(set(paginas)) or any(i["enc"] != "jpeg" for i in imgs if i["tipo"] == "image"):
            print(f"ATENÇÃO {pdf.name}: não é uma imagem JPEG por página; extraia com pdftoppm -r 300")
            ok = False
            continue
        # temporário DENTRO da saída: mesmo disco (rename funciona) e as páginas com nome não
        # passam pelo /tmp
        with tempfile.TemporaryDirectory(dir=a.saida) as d:
            subprocess.run(["pdfimages", "-j", str(pdf), f"{d}/x"], check=True, capture_output=True)
            arquivos = sorted(Path(d).glob("x-*.jpg"))
            for img, arq in zip([i for i in imgs if i["tipo"] == "image"], arquivos):
                if a.pular_capa and img["pagina"] == 1:
                    continue
                arq.rename(a.saida / f"{prova}_pag{img['pagina']}.jpg")
        print(f"{pdf.name}: {len(paginas)} páginas ({', '.join(str(p) for p in paginas)}), "
              f"{'/'.join(sorted({i['x_ppi'] for i in imgs}))} ppi")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
