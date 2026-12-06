"""Do JSON exportado do Label Studio aos recortes e ao manifesto.

    python preparar_dataset.py EXPORT.json [--dataset dataset]

Entradas (em --dataset):
    originais/   páginas inteiras anonimizadas, nomeadas P04_pag3.jpg (prova, página)
    provas.csv   prova_id,aluno_id,materia,split   (aluno_id é pseudônimo; a chave nome -> id
                 fica FORA do repositório)

Saídas:
    recortes/<amostra>_<k>.png        recortes da resposta, em ordem de leitura (k = 1, 2, …);
                                      depois deles, as contas complementares
    contexto/<amostra>_pergunta.png   recortes de pergunta/enunciado, para transcrever o texto
    manifesto.jsonl                   uma linha por item (inclusive em branco)

O que o script faz com o JSON:
    - remove o prefixo que o Label Studio põe no nome do arquivo (09e8dcb6-P04_pag3.jpg);
    - junta caixa, texto (questao) e escolha (marca) pelo mesmo `id` de região;
    - converte porcentagem em pixel (pixel = % / 100 × dimensão original);
    - acusa caixas duplicadas (mesmo rótulo e mesmas coordenadas) e caixas sem `questao`;
    - agrupa por (prova, questao): Q5a, Q5b… viram amostras; Q5 é enunciado compartilhado.

Ordem dos recortes: resposta por (página, y, x); conta_complementar depois, também por
(página, y, x). Se a ordem de leitura real for outra, edite `recortes` no manifesto e marque
`ordem_manual: true`: o script não sobrescreve.

Rodar de novo é seguro: campos preenchidos à mão no manifesto (rotulo, linhas_com_erro,
erros_aluno, flags, observacoes, …) são preservados; só os campos derivados das caixas são
recalculados.
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

from comum import ler_jsonl, escrever_jsonl, RAIZ

PADRAO_ARQUIVO = re.compile(r"(?P<prova>P\d+)[_-]pag(?P<pagina>\d+)", re.I)
PREFIXO_LS = re.compile(r"^[0-9a-f]{8}-")
# Q5 (questão), Q5a (item com letra) ou Q1.2 (subitem numerado, como na prova): item = "a" ou "2"
PADRAO_QUESTAO = re.compile(r"^Q(?P<num>\d+)(?:(?P<item>[a-z])|\.(?P<sub>\d+))?$")

# campos que vêm das caixas (sempre recalculados); o resto do manifesto é do anotador
DERIVADOS = {"amostra_id", "prova_id", "aluno_id", "materia", "split", "questao", "item",
             "recortes", "regioes", "n_imagens", "n_complementares", "foto_original",
             "contexto", "regioes_internas", "tem_marca_professor", "questao_objetiva", "em_branco", "rotulo", "n_linhas"}

PADROES_ANOTADOR = {
    "enunciado": "", "linhas_complementares": [], "linhas_com_erro": [], "erros_aluno": [],
    "linhas_com_rasura": [], "tem_ruido": False, "tem_figura": False,
    "tem_anotacao_grafica": False, "layout_colunas": False, "ordem_ambigua": False,
    "descartada": False, "motivo": "", "pre_anotado": "", "versao_guia": "",
    "data_anotacao": "", "observacoes": "", "ordem_manual": False,
}


def nome_limpo(caminho: str) -> str:
    return PREFIXO_LS.sub("", Path(caminho).name)


def regioes_da_tarefa(tarefa: dict, avisos: list) -> list[dict]:
    """Junta caixa + questao + marca pelo id. Usa a anotação mais recente da tarefa."""
    anots = [a for a in tarefa.get("annotations", []) if not a.get("was_cancelled")]
    arquivo = nome_limpo(tarefa["data"]["image"])
    if not anots:
        return []
    if len(anots) > 1:
        avisos.append(f"{arquivo}: {len(anots)} anotações; usando a mais recente "
                      "(apague as antigas no Label Studio)")
    anot = max(anots, key=lambda a: (a.get("updated_at") or "", a.get("id") or 0))
    por_id = defaultdict(dict)
    for r in anot["result"]:
        reg = por_id[r["id"]]
        v = r.get("value", {})
        if r["type"] == "rectanglelabels":
            W, H = r["original_width"], r["original_height"]
            if v.get("rotation"):
                avisos.append(f"{arquivo}: caixa {r['id']} rotacionada ({v['rotation']}°); rotação ignorada")
            reg.update(rotulo=v["rectanglelabels"][0], W=W, H=H,
                       px=(round(v["x"] / 100 * W), round(v["y"] / 100 * H),
                           round((v["x"] + v["width"]) / 100 * W), round((v["y"] + v["height"]) / 100 * H)))
        elif r["type"] == "textarea":
            reg["questao"] = " ".join(v.get("text", [])).strip()
        elif r["type"] == "choices":
            reg["marca"] = "tem_marca_professor" in v.get("choices", [])
            reg["objetiva"] = "questao_objetiva" in v.get("choices", [])
    regs = []
    for rid, reg in por_id.items():
        if "rotulo" not in reg:
            continue
        reg.update(id=rid, arquivo=arquivo)
        if not reg.get("questao"):
            avisos.append(f"{arquivo}: caixa '{reg['rotulo']}' {rid} sem campo questao (confirmou com Enter?)")
        regs.append(reg)
    vistos = set()
    for reg in regs:
        chave = (reg["rotulo"], reg["px"])
        if chave in vistos:
            avisos.append(f"{arquivo}: caixa duplicada '{reg['rotulo']}' em {reg['px']}")
        vistos.add(chave)
    return regs


def fracao_dentro(a: dict, b: dict) -> float:
    """Fração da área da caixa a que está dentro da caixa b (mesma página)."""
    if a["arquivo"] != b["arquivo"]:
        return 0.0
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = a["px"], b["px"]
    w, h = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    area = max((ax1 - ax0) * (ay1 - ay0), 1)
    return max(w, 0) * max(h, 0) / area


def ler_provas(caminho: Path) -> dict:
    if not caminho.exists():
        return {}
    with open(caminho, encoding="utf-8") as f:
        return {l["prova_id"]: l for l in csv.DictReader(f)}


def recortar(origem: Path, px, destino: Path):
    destino.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(origem) as im:
        im.crop(px).save(destino)   # PNG: o JPEG original já tem perdas, não somar outra


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", type=Path, help="JSON exportado do Label Studio")
    ap.add_argument("--dataset", type=Path, default=RAIZ / "dataset")
    ap.add_argument("--sem-recortes", action="store_true", help="só o manifesto (não grava imagens)")
    a = ap.parse_args()
    ds = a.dataset
    avisos = []

    tarefas = json.loads(a.export.read_text(encoding="utf-8"))
    provas = ler_provas(ds / "provas.csv")

    # (prova, questao) -> regiões
    grupos = defaultdict(list)
    for t in tarefas:
        arquivo = nome_limpo(t["data"]["image"])
        m = PADRAO_ARQUIVO.search(arquivo)
        if not m:
            avisos.append(f"{arquivo}: nome fora do padrão P04_pag3.jpg; tarefa ignorada")
            continue
        prova, pagina = m.group("prova").upper(), int(m.group("pagina"))
        if not (ds / "originais" / arquivo).exists():
            avisos.append(f"{arquivo}: não está em {ds / 'originais'}")
        for reg in regioes_da_tarefa(t, avisos):
            reg["pagina"] = pagina
            if reg.get("questao"):
                grupos[(prova, reg["questao"].strip().replace(" ", ""))].append(reg)

    # conteúdo de uma questão dentro da resposta de OUTRA: sairia no recorte errado
    todas = [(q, r) for (_, q), rs in grupos.items() for r in rs if r["rotulo"] in ("resposta", "conta_complementar")]
    for q1, r1 in todas:
        for q2, r2 in todas:
            if q1 != q2 and r2["rotulo"] == "resposta" and fracao_dentro(r1, r2) > 0.5:
                avisos.append(f"{r1['arquivo']}: caixa '{r1['rotulo']}' {q1} ({r1['id']}) está dentro da "
                              f"resposta {q2} ({r2['id']}): sairia no recorte da {q2}")

    existentes = {l["amostra_id"]: l for l in ler_jsonl(ds / "manifesto.jsonl")}
    novas = {}
    for (prova, questao), regs in sorted(grupos.items()):
        q = PADRAO_QUESTAO.match(questao)
        if not q:
            avisos.append(f"{prova}: questao '{questao}' fora do padrão Q5 / Q5a / Q1.2")
            continue
        item = q.group("item") or q.group("sub") or ""
        ordem = lambda r: (r["pagina"], r["px"][1], r["px"][0])
        resp = sorted([r for r in regs if r["rotulo"] == "resposta"], key=ordem)
        comp = sorted([r for r in regs if r["rotulo"] == "conta_complementar"], key=ordem)
        # conta (ex.: armada) DENTRO da resposta da mesma questão: já está no recorte da resposta.
        # Não vira recorte próprio (seria transcrita duas vezes); fica registrada como região interna.
        internas = [c for c in comp if any(fracao_dentro(c, r) > 0.5 for r in resp)]
        comp = [c for c in comp if c not in internas]
        for c in internas:
            if max(fracao_dentro(c, r) for r in resp) < 0.98:
                avisos.append(f"{prova}_{questao}: conta {c['id']} passa da borda da resposta "
                              "(estenda a caixa da resposta para não cortar a conta)")
        perg = sorted([r for r in regs if r["rotulo"] == "pergunta"], key=ordem)
        if not (resp or comp or perg):
            continue  # só enunciado (Q5 compartilhado): entra como contexto dos itens Q5a, Q5b…
        amostra_id = f"{prova}_{questao}"
        # enunciado: o compartilhado (Q5) e, se houver, o do próprio item (a linha "(1.2) … O produto
        # vetorial" numa caixa enunciado Q1.2, como na P01 e na P18); questão sem itens (Q3): o próprio
        compartilhado = grupos.get((prova, f"Q{q.group('num')}"), []) if item else []
        enun = compartilhado + regs
        # objetiva: marcada na pergunta ou num enunciado (o próprio ou o compartilhado). Ser objetiva é
        # da questão, não da resposta: a marca numa resposta/complementar é a escolha que o Label
        # Studio repete na caixa nova (P18) e é ignorada, com aviso.
        DA_QUESTAO = ("pergunta", "enunciado")
        objetiva = any(r.get("objetiva") for r in regs + compartilhado if r["rotulo"] in DA_QUESTAO)
        for r in regs:
            if r.get("objetiva") and r["rotulo"] not in DA_QUESTAO:
                avisos.append(f"{amostra_id}: questao_objetiva na caixa '{r['rotulo']}' {r['id']} "
                              "ignorada (vale só em pergunta ou enunciado)")
        enun = sorted([r for r in enun if r["rotulo"] == "enunciado"], key=ordem)
        if len(perg) > 1:
            avisos.append(f"{amostra_id}: {len(perg)} caixas de pergunta (o guia pede uma por item)")
        if not perg and not (enun and not item):  # questão sem itens pode ter só o enunciado
            avisos.append(f"{amostra_id}: sem caixa de pergunta")
        if comp and not resp:
            avisos.append(f"{amostra_id}: conta complementar sem resposta")

        regioes, recortes = [], []
        for k, r in enumerate(resp + comp, 1):
            destino = f"recortes/{amostra_id}_{k}.png"
            recortes.append(destino)
            regioes.append({"arquivo": r["arquivo"], "pagina": r["pagina"], "caixa_px": list(r["px"]),
                            "tipo": r["rotulo"], "marca_professor": bool(r.get("marca")),
                            "id_label_studio": r["id"]})
        contexto = []
        for k, r in enumerate(enun + perg, 1):
            contexto.append({"arquivo": f"contexto/{amostra_id}_{r['rotulo']}_{k}.png", "origem": r["arquivo"],
                             "caixa_px": list(r["px"]), "tipo": r["rotulo"]})

        info = provas.get(prova, {})
        if not info:
            avisos.append(f"{prova}: ausente de provas.csv (aluno_id, materia, split ficam vazios)")
        rotulo = ds / "rotulos" / f"{amostra_id}.tex"
        n_linhas = None
        if rotulo.exists():
            from normalizador import linhas
            n_linhas = len(linhas(rotulo.read_text(encoding="utf-8")))

        anterior = existentes.get(amostra_id, {})
        linha = {**PADROES_ANOTADOR, **anterior}
        if anterior.get("ordem_manual"):
            regioes, recortes = anterior.get("regioes", regioes), anterior.get("recortes", recortes)
        linha.update({
            "amostra_id": amostra_id, "prova_id": prova, "aluno_id": info.get("aluno_id", ""),
            "materia": info.get("materia", ""), "split": info.get("split", ""),
            "questao": f"Q{q.group('num')}", "item": item,
            "recortes": recortes, "regioes": regioes, "n_imagens": sum(r["tipo"] == "resposta" for r in regioes),
            "n_complementares": sum(r["tipo"] == "conta_complementar" for r in regioes),
            "foto_original": sorted({r["arquivo"] for r in regioes}),
            "contexto": contexto,
            "regioes_internas": [{"arquivo": r["arquivo"], "pagina": r["pagina"], "caixa_px": list(r["px"]),
                                  "tipo": r["rotulo"], "id_label_studio": r["id"]} for r in internas],
            "tem_marca_professor": any(r["marca_professor"] for r in regioes),
            "questao_objetiva": objetiva,
            "em_branco": not resp,
            "rotulo": f"rotulos/{amostra_id}.tex" if rotulo.exists() else "",
            "n_linhas": n_linhas,
        })
        novas[amostra_id] = linha

        if not a.sem_recortes:
            for reg, destino in zip(regioes, recortes):
                recortar(ds / "originais" / reg["arquivo"], tuple(reg["caixa_px"]), ds / destino)
            for c in contexto:
                recortar(ds / "originais" / c["origem"], tuple(c["caixa_px"]), ds / c["arquivo"])

    # amostras de outros exports (outros lotes) continuam no manifesto
    for k, v in existentes.items():
        novas.setdefault(k, v)
    escrever_jsonl(ds / "manifesto.jsonl", [novas[k] for k in sorted(novas)])

    n_amostras = sum(1 for v in novas.values() if not v.get("em_branco"))
    print(f"{len(novas)} itens no manifesto ({n_amostras} com resposta, "
          f"{len(novas) - n_amostras} em branco)")
    for av in avisos:
        print("AVISO", av, file=sys.stderr)


if __name__ == "__main__":
    main()
