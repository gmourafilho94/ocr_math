"""Renomeia os PDFs para o id da prova a partir da chave privada.

    python ferramentas/renomear_provas.py rascunho ~/provas_privadas   # cria chave.csv para editar
    python ferramentas/renomear_provas.py aplicar  ~/provas_privadas   # renomeia pdfs/ conforme a chave

A chave (prova_id, aluno_id, nome, matricula, arquivo_original) fica SÓ em ~/provas_privadas,
nunca no repositório. `aplicar` é reversível: o nome original continua na chave.
"""

import csv
import re
import sys
from pathlib import Path

CAMPOS = ["prova_id", "aluno_id", "nome", "matricula", "arquivo_original"]


def rascunho(base: Path):
    chave = base / "chave.csv"
    if chave.exists():
        sys.exit(f"{chave} já existe; edite-o ou apague-o antes")
    pdfs = sorted(p.name for p in (base / "pdfs").glob("*.pdf"))
    with open(chave, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        for k, nome in enumerate(pdfs, 1):
            w.writerow({"prova_id": f"P{k:02d}", "aluno_id": f"A{k:02d}", "nome": "", "matricula": "",
                        "arquivo_original": nome})
    print(f"{len(pdfs)} linhas em {chave} (ids sequenciais: ajuste antes de aplicar)")


def aplicar(base: Path):
    with open(base / "chave.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    ids = [l["prova_id"] for l in linhas]
    erros = [i for i in ids if not re.fullmatch(r"P\d{2}", i)]
    if erros or len(ids) != len(set(ids)):
        sys.exit(f"prova_id inválido ou repetido: {erros or 'repetidos'}")
    feitos = 0
    for l in linhas:
        origem, destino = base / "pdfs" / l["arquivo_original"], base / "pdfs" / f"{l['prova_id']}.pdf"
        if destino.exists():
            continue
        if not origem.exists():
            print(f"não encontrado: linha de {l['prova_id']}")
            continue
        origem.rename(destino)
        feitos += 1
    print(f"{feitos} renomeados; {len(linhas) - feitos} já estavam com o id ou faltaram")


if __name__ == "__main__":
    {"rascunho": rascunho, "aplicar": aplicar}[sys.argv[1]](Path(sys.argv[2]).expanduser())
