"""Sensibilidade da ablação: quanto compilaria se a saída sem delimitador viesse em align*.

Por que existe
    Na ablação do prompt, os degraus sem a regra de formato (A0 e A1) derrubaram a compilação do
    Qwen4 para 12%. Olhando as saídas, a leitura estava razoável: o modelo só não colocava a
    matemática dentro de nenhum ambiente. O relatório precisava separar "não compila porque leu
    mal" de "não compila porque esqueceu o delimitador", sem alterar o número oficial.

Como foi usado
    Não faz parte da anotação no Label Studio: roda depois, sobre as predições da ablação. O
    número oficial ficou como encontrado, e este script deu o dado comparativo da nota do
    relatório (relatorios/teste_ablacao/LEIAME.md): Qwen4 A0 11,6% -> 65,9%, A1 11,6% -> 61,2%;
    9B A1 52,7% -> 73,6%; 35B S 81,4% -> 95,3%.

    python ferramentas/compilar_com_delimitador.py \\
        --pred q4_a0_p1=predicoes/teste_q4_abl_a0_p1 --pred q4_a1_p1=predicoes/teste_q4_abl_a1_p1

    Exemplo: a saída "\\vec{AB} = B - A" (sem delimitador, o pdflatex recusa) vira
    "\\begin{align*} \\vec{AB} = B - A \\end{align*}" e compila.

Sem a regra de formato (degraus A0 e A1), alguns modelos escrevem as linhas de matemática sem
nenhum delimitador (`\\vec{AB} = B - A` em modo texto), e o pdflatex recusa. Isso é falha de
formato, não de leitura: o CER já é medido sobre o LaTeX extraído, compile ou não.

Aqui, cada saída que NÃO compilou e não tem delimitador de matemática é envolvida em
`\\begin{align*} ... \\end{align*}`, uma linha da saída por linha do ambiente, e recompilada.
As predições não são alteradas; o resultado é só um dado comparativo para a nota do relatório.
"""
import argparse
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from comum import ler_jsonl  # noqa: E402
from validador import compilar  # noqa: E402

DELIMITADOR = re.compile(r"\\begin\{|\\\[|\\\(|\$")


def sem_delimitador(latex: str) -> bool:
    return bool(latex.strip()) and not DELIMITADOR.search(latex)


def envolver(latex: str) -> str:
    linhas = [l.strip().rstrip("\\").strip() for l in latex.strip().splitlines()]
    linhas = [l for l in linhas if l]
    return "\\begin{align*}\n" + " \\\\\n".join(linhas) + "\n\\end{align*}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", action="append", required=True, help="nome=pasta")
    ap.add_argument("--saida", type=Path, help="arquivo .md (padrão: só imprime)")
    a = ap.parse_args()

    linhas = ["| pipeline | n | compila | sem delimitador e não compila | recuperadas em align* "
              "| compila se delimitado |", "|---|---|---|---|---|---|"]
    for item in a.pred:
        nome, pasta = item.split("=", 1)
        preds = ler_jsonl(Path(pasta) / "predicoes.jsonl")
        n = len(preds)
        ok = sum(bool(p.get("compila")) for p in preds)
        alvo = [p for p in preds if not p.get("compila") and sem_delimitador(p.get("latex") or "")]
        recup = sum(compilar(envolver(p["latex"])).ok for p in alvo)
        linhas.append(f"| {nome} | {n} | {ok / n:.1%} | {len(alvo)} | {recup} | {(ok + recup) / n:.1%} |")
        print(linhas[-1], flush=True)

    texto = "\n".join(linhas) + "\n"
    if a.saida:
        a.saida.write_text(texto, encoding="utf-8")


if __name__ == "__main__":
    main()
