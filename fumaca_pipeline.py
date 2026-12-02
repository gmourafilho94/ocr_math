"""Teste de fumaça dos pipelines 1 e 2 (com a nova tentativa) antes de existir o dataset real.

    python fumaca_pipeline.py --modelo ~/modelos/Qwen3.5-35B-A3B          (NPAD: npad/fumaca_pipeline.sbatch)
    python fumaca_pipeline.py --backend simulado                          (ensaio local, sem GPU)

Problema: com imagens fáceis o rascunho compila de primeira e o pipeline 2 nunca chama o Qwen de
novo. Solução: SABOTAR o rascunho de propósito, de forma controlada.

    1. mini-dataset sintético (3 amostras, uma com duas imagens) -> manifesto em <saida>/dataset
    2. pipeline 1 de verdade (gerar_rascunhos.py)                -> <saida>/p1
    3. cópia dos rascunhos com uma chave '}' removida em todas as amostras menos a última,
       recompilada para gravar a mensagem de erro REAL do compilador -> <saida>/p1_sabotado
    4. pipeline 2 de verdade (loop_validador.py) sobre a cópia    -> <saida>/p2
    5. resumo: a nova tentativa compilou? quantas tentativas? e o mais importante: o conteúdo
       voltou a ser o do rascunho original (CER entre p2 e p1 após normalizar)? Uma correção que
       muda sinais ou números é exatamente a sobrecorreção que o pipeline 2 não pode introduzir.

A amostra não sabotada testa o caminho "sem gatilho": tentativas = 1, sem chamar o modelo.
Limitação: o erro sabotado é artificial (uma chave a menos); os erros reais virão do dev.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from comum import RAIZ, escrever_jsonl, ler_jsonl
from fumaca_qwen import imagem_sintetica
from validador import checar_formato, compilar, fidelidade

AMOSTRAS = [  # (id, textos das imagens, rótulo usado só pelo leitor simulado)
    ("F01_Q1a", ["2x + 3 = 7  =>  x = 5"], "2x + 3 = 7 \\Rightarrow x = 5"),
    ("F01_Q1b", ["AB = B - A = <1, -4, 2>", "||AB|| = sqrt(21)"],
     "\\vec{AB} = B - A = \\langle 1, -4, 2 \\rangle \\\\\n\\|\\vec{AB}\\| = \\sqrt{21}"),
    ("F01_Q2", ["u . v = 1*2 + 3*(-1) = -1"], "u \\cdot v = 1 \\cdot 2 + 3 \\cdot (-1) = -1"),
]


def montar_dataset(ds: Path):
    for sub in ("recortes", "rotulos"):
        (ds / sub).mkdir(parents=True, exist_ok=True)
    linhas = []
    for aid, textos, rotulo in AMOSTRAS:
        recortes = []
        for k, t in enumerate(textos, 1):
            imagem_sintetica(t, ds / "recortes" / f"{aid}_{k}.png")
            recortes.append(f"recortes/{aid}_{k}.png")
        (ds / "rotulos" / f"{aid}.tex").write_text(f"\\begin{{align*}}\n{rotulo}\n\\end{{align*}}\n")
        linhas.append({"amostra_id": aid, "prova_id": "F01", "split": "dev", "recortes": recortes,
                       "n_imagens": len(recortes), "rotulo": f"rotulos/{aid}.tex", "em_branco": False})
    escrever_jsonl(ds / "manifesto.jsonl", linhas)


def sabotar(texto: str) -> str | None:
    """Remove a última '}' do CONTEÚDO (entre \\begin{align*} e \\end); sem chaves no conteúdo, remove o
    \\end{align*}. None se não houver o que quebrar."""
    ini = texto.find("\\begin{align*}")
    ini = ini + len("\\begin{align*}") if ini >= 0 else 0
    fim = texto.rfind("\\end")
    k = texto.rfind("}", ini, fim if fim >= 0 else len(texto))
    if k >= 0:
        return texto[:k] + texto[k + 1:]
    if "\\end{align*}" in texto:
        return texto.replace("\\end{align*}", "", 1)
    return None


def rodar(script: str, *args):
    print(f"\n$ python {script} {' '.join(map(str, args))}", flush=True)
    r = subprocess.run([sys.executable, str(RAIZ / script), *map(str, args)], cwd=RAIZ)
    if r.returncode:
        raise SystemExit(f"{script} terminou com código {r.returncode}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--saida", type=Path, default=Path("fumaca_pipeline"))
    ap.add_argument("--backend", choices=["transformers", "simulado"], default="transformers")
    ap.add_argument("--modelo", default=None)
    ap.add_argument("--raciocinio", action="store_true")
    a = ap.parse_args()
    if a.saida.exists():
        shutil.rmtree(a.saida)  # sempre do zero: os scripts retomam o que já existe
    ds, p1, p1s, p2 = a.saida / "dataset", a.saida / "p1", a.saida / "p1_sabotado", a.saida / "p2"
    montar_dataset(ds)
    comuns = ["--split", "dev", "--manifesto", ds / "manifesto.jsonl", "--backend", a.backend]
    comuns += ["--modelo", a.modelo] if a.modelo else []
    comuns += ["--raciocinio"] if a.raciocinio else []

    rodar("gerar_rascunhos.py", *comuns, "--saida", p1)

    shutil.copytree(p1, p1s)
    originais = ler_jsonl(p1 / "predicoes.jsonl")
    sabotadas = []
    for i, p in enumerate(originais):
        quebrado = sabotar(p["latex"]) if i < len(originais) - 1 else None
        if quebrado is None:
            continue
        c = compilar(quebrado, json.loads(sorted(p1.glob("meta_*.json"))[-1].read_text())["motor"])
        p.update(saida_bruta=f"```latex\n{quebrado}\n```", latex=quebrado, compila=c.ok, erro=c.erro,
                 avisos_formato=checar_formato(quebrado), sabotado=True)
        sabotadas.append(p["amostra_id"])
        print(f"\nsabotada {p['amostra_id']}: compila={c.ok} | erro: {c.erro}")
    escrever_jsonl(p1s / "predicoes.jsonl", originais)

    rodar("loop_validador.py", *comuns, "--rascunhos", p1s, "--saida", p2)

    orig = {p["amostra_id"]: p for p in ler_jsonl(p1 / "predicoes.jsonl")}
    resumo = []
    print(f"\n{'amostra':<10} {'sabotada':>8} {'tentativas':>10} {'compila':>8} {'CER p2 x p1':>12}  mesma saída?")
    for p in ler_jsonl(p2 / "predicoes.jsonl"):
        o = orig[p["amostra_id"]]
        f = fidelidade(p["latex"], o["latex"])
        r = {"amostra_id": p["amostra_id"], "sabotada": p["amostra_id"] in sabotadas,
             "tentativas": p["tentativas"], "compila": p["compila"], "cer_p2_vs_p1": round(f["cer"], 4),
             "igual_ao_p1": f["exato"], "latex_p1": o["latex"], "latex_p2": p["latex"]}
        resumo.append(r)
        print(f"{r['amostra_id']:<10} {str(r['sabotada']):>8} {r['tentativas']:>10} {str(r['compila']):>8} "
              f"{r['cer_p2_vs_p1']:>12}  {r['igual_ao_p1']}")
    (a.saida / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")

    # nova tentativa esperada: sabotada, ou rascunho original que já não compilava
    ok = all(r["compila"] for r in resumo) and all(
        (r["tentativas"] > 1) == (r["sabotada"] or not orig[r["amostra_id"]]["compila"]) for r in resumo)
    print(f"\nencanamento do pipeline 2: {'OK' if ok else 'FALHOU'} "
          f"(tudo compila no fim; nova tentativa só onde o rascunho não compilava); "
          f"conteúdo preservado em {sum(r['igual_ao_p1'] for r in resumo)}/{len(resumo)}")
    print(f"resumo em {a.saida / 'resumo.json'}")


if __name__ == "__main__":
    main()
