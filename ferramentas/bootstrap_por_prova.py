"""Intervalos de confiança por bootstrap de PROVA (as amostras de um aluno não são independentes).

Por que existe
    O teste tem 129 amostras, mas só 16 provas (16 alunos). As amostras de um mesmo aluno se
    parecem: mesma letra, mesmo tipo de erro. Um intervalo de confiança que trate as 129 como
    independentes sai estreito demais. Aqui a unidade sorteada é a prova inteira: cada uma das
    B reamostragens escolhe 16 provas com reposição e recalcula as métricas, e o intervalo vem
    da variação entre essas reamostragens.

Como foi usado
    Não faz parte da anotação no Label Studio: roda depois, sobre a saída do avaliar.py. Gerou os
    intervalos da apresentação e do relatório, por exemplo "Qwen4 × Qwen3.5-35B-A3B no CER:
    −6,1 pp, IC95% [−10,8; −1,5]", a única diferença de CER entre modelos que exclui o zero.
    Também foi rodado por modelo nas predições da ablação (relatorios/teste_ablacao/).

    python ferramentas/bootstrap_por_prova.py relatorios/teste_modelos
    python ferramentas/bootstrap_por_prova.py relatorios/teste_modelos --pipelines q9b_p1 q4_p1 q35_p1 --b 10000

Lê por_amostra.csv e erros_aluno.csv da saída do avaliar.py. Reamostra as provas com reposição e
recalcula, por pipeline: CER de bloco (soma das distâncias / soma dos tokens da referência),
preservação e sobrecorreção (fração dos erros do aluno; *_fora_do_par conta junto). Diferenças entre
pipelines são pareadas (a mesma reamostragem para os dois). IC95% pelo percentil.
"""

import argparse
import csv
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path


def carregar(pasta: Path):
    am, er = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    with open(pasta / "por_amostra.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            am[r["pipeline"]][r["amostra_id"]] = (int(r["dist"]), int(r["n_ref"]))
    with open(pasta / "erros_aluno.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            er[r["pipeline"]][r["amostra_id"]].append(r["classe"])
    return am, er


def metricas(am, er, p, amostras):
    d = sum(am[p][a][0] for a in amostras)
    n = sum(am[p][a][1] for a in amostras)
    cl = [c for a in amostras for c in er[p].get(a, [])]
    pres = sum(c.startswith("preservado") for c in cl) / max(len(cl), 1)
    sob = sum(c.startswith("sobrecorrigido") for c in cl) / max(len(cl), 1)
    return d / max(n, 1), pres, sob


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pasta", type=Path)
    ap.add_argument("--pipelines", nargs="*")
    ap.add_argument("--b", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    am, er = carregar(a.pasta)
    pipes = a.pipelines or sorted(am)
    por_prova = defaultdict(list)
    for x in am[pipes[0]]:
        por_prova[x.split("_")[0]].append(x)
    provas = sorted(por_prova)
    todas = [x for p in provas for x in por_prova[p]]
    rng = random.Random(a.seed)
    reps = []
    for _ in range(a.b):
        amostras = [x for p in rng.choices(provas, k=len(provas)) for x in por_prova[p]]
        reps.append({p: metricas(am, er, p, amostras) for p in pipes})

    def ic(xs):
        xs = sorted(xs)
        return xs[int(0.025 * len(xs))], xs[min(int(0.975 * len(xs)), len(xs) - 1)]

    nomes = ("CER bloco", "preservação", "sobrecorreção")
    print(f"Bootstrap por prova: {len(provas)} provas, {len(todas)} amostras, B = {a.b}, seed {a.seed}\n")
    print("| pipeline | " + " | ".join(nomes) + " |\n|---|---|---|---|")
    for p in pipes:
        m = metricas(am, er, p, todas)
        cel = [f"{m[k]:.1%} [{ic([r[p][k] for r in reps])[0]:.1%}, {ic([r[p][k] for r in reps])[1]:.1%}]"
               for k in range(3)]
        print(f"| {p} | " + " | ".join(cel) + " |")
    print("\n| diferença | " + " | ".join("Δ " + n for n in nomes) + " |\n|---|---|---|---|")
    for x, y in combinations(pipes, 2):
        mx, my = metricas(am, er, x, todas), metricas(am, er, y, todas)
        cel = []
        for k in range(3):
            lo, hi = ic([r[x][k] - r[y][k] for r in reps])
            marca = " *" if lo > 0 or hi < 0 else ""
            cel.append(f"{mx[k] - my[k]:+.1%} [{lo:+.1%}, {hi:+.1%}]{marca}")
        print(f"| {x} − {y} | " + " | ".join(cel) + " |")
    print("\n\\* o IC95% não contém zero.")


if __name__ == "__main__":
    main()
