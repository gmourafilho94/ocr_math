"""Pipeline 2 — Qwen + nova tentativa guiada pelo validador. Sem treino.

    python loop_validador.py --split dev --rascunhos predicoes/dev_p1 --saida predicoes/dev_p2 \\
        --modelo ~/modelos/Qwen3.5-35B-A3B [--raciocinio]

Parte dos rascunhos do pipeline 1 (a MESMA primeira tentativa, para que a comparação mude uma
coisa só). Para cada amostra:
    o rascunho dispara o gatilho?  não -> saída = rascunho (tentativas = 1)
                                   sim -> devolve ao Qwen a conversa original (com a foto), a
                                          resposta anterior e a mensagem do validador; repete até
                                          --max-tentativas (contando o rascunho)

Gatilhos (--gatilhos):
    compilacao   o LaTeX não compila (o do trabalho)
    formato      sem align* ou [ilegível]/[figura] fora de \\text (alternativa, decisão em aberto)

Use as mesmas opções de leitor (--raciocinio, --max-tokens…) do pipeline 1: o script confere
com o meta do rascunho e avisa se forem diferentes.
"""

import argparse
import json
import time
from pathlib import Path

from comum import RAIZ, amostras_do_manifesto, anexar_jsonl, ler_jsonl, metadados_execucao, sha256
from gerar_rascunhos import args_comuns, checar_congelado, criar, registro_resposta
from leitor import conversa_inicial
from validador import VERSAO_NORMALIZADOR


def disparou(reg: dict, gatilhos: list[str]) -> str | None:
    """Mensagem para o leitor, ou None se a saída for aceita (ou se não houver o que corrigir)."""
    if reg.get("raciocinio_incompleto"):  # não há LaTeX: pedir "corrija a sintaxe" não faz sentido
        return None
    if "compilacao" in gatilhos and not reg["compila"]:
        return reg["erro"]
    if "formato" in gatilhos and reg["avisos_formato"]:
        return "A saída não segue o formato pedido: " + "; ".join(reg["avisos_formato"])
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args_comuns(ap)
    ap.add_argument("--rascunhos", type=Path, required=True, help="pasta de saída do pipeline 1")
    ap.add_argument("--prompt-retentativa", type=Path, default=RAIZ / "prompts" / "nova_tentativa_v1.txt")
    ap.add_argument("--max-tentativas", type=int, default=3, help="total, contando o rascunho")
    ap.add_argument("--gatilhos", nargs="+", choices=["compilacao", "formato"], default=["compilacao"])
    a = ap.parse_args()
    a.prompt_retentativa = a.prompt_retentativa.resolve()
    checar_congelado(a.prompt_retentativa, a.split)

    metas = sorted((a.rascunhos).glob("meta_*.json"))
    meta1 = json.loads(metas[-1].read_text()) if metas else {}
    prompt1 = RAIZ / meta1.get("prompt", "prompts/leitor_v1.txt")
    if meta1 and sha256(prompt1) != meta1.get("prompt_sha256"):
        raise SystemExit(f"{prompt1} mudou desde o pipeline 1: a conversa não seria a mesma")

    rascunhos = {p["amostra_id"]: p for p in ler_jsonl(a.rascunhos / "predicoes.jsonl")}
    amostras = [s for s in amostras_do_manifesto(a.manifesto, a.split, a.amostras)[:a.limite]
                if s["amostra_id"] in rascunhos]
    feitas = {p["amostra_id"] for p in ler_jsonl(a.saida / "predicoes.jsonl")}
    pendentes = [s for s in amostras if s["amostra_id"] not in feitas]
    precisam = [s for s in pendentes if disparou(rascunhos[s["amostra_id"]], a.gatilhos)]
    print(f"{len(amostras)} rascunhos; {len(pendentes)} pendentes; {len(precisam)} disparam o gatilho")

    dataset, leitor = (a.manifesto.parent, None)
    if precisam:  # só carrega o modelo se houver nova tentativa a fazer
        dataset, leitor = criar(a)
        l1 = meta1.get("leitor", {})
        for chave in ("backend", "modelo", "pesos_sha256", "raciocinio", "max_tokens", "max_pixels",
                      "amostrar", "codigo_remoto"):
            if chave in l1 and l1[chave] != leitor.descricao.get(chave):
                print(f"AVISO: {chave} = {leitor.descricao.get(chave)} aqui e {l1[chave]} no rascunho")
    prompt1_txt = prompt1.read_text(encoding="utf-8")
    retentativa = a.prompt_retentativa.read_text(encoding="utf-8")
    a.motor = a.motor or meta1.get("motor")
    meta = metadados_execucao(pipeline=2, split=a.split, rascunhos=str(a.rascunhos),
                              prompt_retentativa=str(a.prompt_retentativa.relative_to(RAIZ)),
                              prompt_retentativa_sha256=sha256(a.prompt_retentativa),
                              max_tentativas=a.max_tentativas, gatilhos=a.gatilhos, motor=a.motor,
                              normalizador=VERSAO_NORMALIZADOR,
                              leitor=leitor.descricao if leitor else None, meta_rascunho=meta1)
    a.saida.mkdir(parents=True, exist_ok=True)
    with open(a.saida / f"meta_{time.strftime('%Y%m%d_%H%M%S')}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    for k, s in enumerate(pendentes, 1):
        r1 = rascunhos[s["amostra_id"]]
        atual, historico = r1, []
        texto1 = prompt1_txt
        if meta1.get("com_enunciado") and s.get("enunciado"):
            texto1 = f"Enunciado da questão (não transcreva): {s['enunciado']}\n\n" + prompt1_txt
        conversa = conversa_inicial(texto1, [dataset / p for p in s["recortes"]],
                                    meta1.get("papel_prompt", "usuario"))
        tentativas = 1
        while tentativas < a.max_tentativas and (msg := disparou(atual, a.gatilhos)):
            historico.append({c: atual[c] for c in ("saida_bruta", "raciocinio", "latex", "compila", "erro",
                                                    "avisos_formato", "tokens_saida", "segundos")})
            conversa += [{"papel": "assistente", "texto": atual["saida_bruta"]},
                         {"papel": "usuario", "texto": retentativa.replace("{erro}", msg)}]
            try:
                atual = registro_resposta(leitor.gerar(conversa, amostra=s), a.motor)
            except Exception as e:  # rascunho em laço (32k tokens) estoura a GPU na nova tentativa
                if type(e).__name__ != "OutOfMemoryError":
                    raise
                historico.pop()
                sem_memoria = True
                print(f"{s['amostra_id']}: sem memória na tentativa {tentativas + 1}; fica a última resposta", flush=True)
                import torch
                torch.cuda.empty_cache()
                break
            tentativas += 1
        else:
            sem_memoria = False
        tudo = historico + [atual]
        linha = {**atual, "amostra_id": s["amostra_id"], "pipeline": 2, "tentativas": tentativas,
                 "sem_memoria": sem_memoria, "historico": historico,
                 "segundos_total": round(sum(t["segundos"] for t in tudo), 3),
                 "tokens_saida_total": sum(t["tokens_saida"] for t in tudo)}
        anexar_jsonl(a.saida / "predicoes.jsonl", linha)
        if tentativas > 1:
            print(f"[{k}/{len(pendentes)}] {s['amostra_id']}: {tentativas} tentativas -> "
                  f"{'compila' if atual['compila'] else 'NÃO compila'}", flush=True)

    preds = ler_jsonl(a.saida / "predicoes.jsonl")
    n_ok = sum(p["compila"] for p in preds)
    n_re = sum(p["tentativas"] > 1 for p in preds)
    print(f"taxa de compilação: {n_ok}/{len(preds)} = {n_ok / max(len(preds), 1):.1%} "
          f"({n_re} amostras com nova tentativa)")


if __name__ == "__main__":
    main()
