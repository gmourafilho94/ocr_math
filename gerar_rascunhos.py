"""Pipeline 1 — Qwen sozinho: a foto vira o rascunho, que é a saída final.

    python gerar_rascunhos.py --split dev --saida predicoes/dev_p1 [--raciocinio] \\
        [--url http://HOST:11434] [--modelo qwen3.5:35b-a3b]

O leitor é um servidor Ollama (docs/servidor.md): prompt fixo + recortes -> LaTeX.

Grava em --saida:
    predicoes.jsonl   uma linha por amostra, gravada assim que fica pronta (retomável: amostras
                      já presentes são puladas, então basta submeter o job de novo se cair)
    meta.json         configuração, prompt e seu sha256, modelo, commit, host, SLURM

Cada predição guarda a saída bruta, o raciocínio, o LaTeX extraído, se compila (e o erro),
avisos de formato, tokens, tempo. A taxa de compilação aparece no fim: medir CEDO no
desenvolvimento, porque se quase tudo compilar, os pipelines 1 e 2 ficam iguais.

Os rascunhos deste script são a entrada do pipeline 2 (loop_validador.py): todos os pipelines
partem do MESMO rascunho.
"""

import argparse
import json
import os
import time
from pathlib import Path

from comum import RAIZ, amostras_do_manifesto, anexar_jsonl, ler_jsonl, metadados_execucao, sha256
from leitor import criar_leitor, extrair_latex
from validador import checar_formato, compilar, motor_padrao, VERSAO_NORMALIZADOR


def checar_congelado(prompt: Path, split: str):
    if split != "teste":
        return
    hashes = {l.split()[0] for l in (RAIZ / "prompts" / "congelados.txt").read_text().splitlines()
              if l.strip() and not l.startswith("#")}
    if sha256(prompt) not in hashes:
        raise SystemExit(f"{prompt} não está congelado (prompts/congelados.txt). Escolha e congele o "
                         "prompt no desenvolvimento antes de rodar no teste.")


def args_comuns(ap):
    ap.add_argument("--manifesto", type=Path, default=RAIZ / "dataset" / "manifesto.jsonl")
    ap.add_argument("--split", choices=["dev", "teste"], required=True)
    ap.add_argument("--amostras", nargs="*", help="só estes amostra_id")
    ap.add_argument("--limite", type=int, help="no máximo N amostras (testes de fumaça)")
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--backend", choices=["ollama", "simulado"], default="ollama")
    ap.add_argument("--modelo", default="qwen3.5:35b-a3b", help="tag do modelo no Ollama")
    ap.add_argument("--url", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
                    help="servidor Ollama (ou variável OLLAMA_URL)")
    ap.add_argument("--raciocinio", action="store_true", help="modo de raciocínio (think) ligado")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="padrão: 4096 sem raciocínio, 16384 com")
    ap.add_argument("--num-ctx", type=int, default=32768, help="janela de contexto pedida ao Ollama")
    ap.add_argument("--amostrar", action="store_true", help="amostragem em vez de decodificação gulosa")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--motor", choices=["pdflatex", "katex"], default=None)


def criar(a):
    a.max_tokens = a.max_tokens or (16384 if a.raciocinio else 4096)
    a.motor = a.motor or motor_padrao()
    dataset = a.manifesto.parent
    return dataset, criar_leitor(a.backend, modelo=a.modelo, url=a.url, raciocinio=a.raciocinio,
                                 max_tokens=a.max_tokens, num_ctx=a.num_ctx,
                                 amostrar=a.amostrar, seed=a.seed, dataset=dataset)


def registro_resposta(r, motor) -> dict:
    latex, extracao = extrair_latex(r.texto)
    c = compilar(latex, motor)
    return {"saida_bruta": r.texto, "raciocinio": r.raciocinio, "latex": latex, "extracao": extracao,
            "compila": c.ok, "erro": c.erro, "avisos_formato": checar_formato(latex),
            "tokens_entrada": r.tokens_entrada, "tokens_saida": r.tokens_saida,
            "segundos": round(r.segundos, 3), **r.extra}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args_comuns(ap)
    ap.add_argument("--prompt", type=Path, default=RAIZ / "prompts" / "leitor_v1.txt")
    ap.add_argument("--com-enunciado", action="store_true",
                    help="inclui o enunciado no prompt (experimento: pode aumentar a sobrecorreção)")
    a = ap.parse_args()
    checar_congelado(a.prompt, a.split)

    amostras = amostras_do_manifesto(a.manifesto, a.split, a.amostras)[:a.limite]
    feitas = {p["amostra_id"] for p in ler_jsonl(a.saida / "predicoes.jsonl")}
    pendentes = [s for s in amostras if s["amostra_id"] not in feitas]
    print(f"{len(amostras)} amostras no split {a.split}; {len(feitas)} já feitas; {len(pendentes)} pendentes")

    dataset, leitor = criar(a)
    prompt = a.prompt.read_text(encoding="utf-8")
    meta = metadados_execucao(pipeline=1, split=a.split, prompt=str(a.prompt.relative_to(RAIZ)),
                              prompt_sha256=sha256(a.prompt), com_enunciado=a.com_enunciado,
                              motor=a.motor, normalizador=VERSAO_NORMALIZADOR, leitor=leitor.descricao,
                              n_amostras=len(amostras))
    a.saida.mkdir(parents=True, exist_ok=True)
    with open(a.saida / f"meta_{time.strftime('%Y%m%d_%H%M%S')}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    for k, s in enumerate(pendentes, 1):
        texto = prompt
        if a.com_enunciado and s.get("enunciado"):
            texto = f"Enunciado da questão (não transcreva): {s['enunciado']}\n\n" + prompt
        conversa = [{"papel": "usuario", "imagens": [dataset / p for p in s["recortes"]], "texto": texto}]
        reg = registro_resposta(leitor.gerar(conversa, amostra=s), a.motor)
        linha = {"amostra_id": s["amostra_id"], "pipeline": 1, "tentativas": 1, **reg,
                 "historico": [], "segundos_total": reg["segundos"],
                 "tokens_saida_total": reg["tokens_saida"]}
        anexar_jsonl(a.saida / "predicoes.jsonl", linha)
        print(f"[{k}/{len(pendentes)}] {s['amostra_id']}: {'compila' if reg['compila'] else 'NÃO compila'}"
              f" | {reg['tokens_saida']} tokens, {reg['segundos']:.1f} s", flush=True)

    preds = ler_jsonl(a.saida / "predicoes.jsonl")
    n_ok = sum(p["compila"] for p in preds)
    print(f"taxa de compilação: {n_ok}/{len(preds)} = {n_ok / max(len(preds), 1):.1%}")


if __name__ == "__main__":
    main()
