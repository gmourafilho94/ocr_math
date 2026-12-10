"""Avaliação: métricas por amostra, por linha e por pipeline, sobrecorreção e McNemar.

    python avaliar.py --split teste --pred p1=predicoes/teste_p1 --pred p2=predicoes/teste_p2 \\
        --saida relatorios/teste

Métricas (rótulo e saída passam pelo MESMO normalizador):
    compila        taxa de compilação (registrada pelo pipeline)
    sem_resposta   raciocínio ligado que não terminou (sem `</think>`): conta como saída vazia que não
                   compila. Predições antigas (antes do campo `raciocinio_incompleto`) são reconhecidas
                   pelo meta da pasta (leitor com raciocínio) e pelo raciocínio vazio
    exato          bloco inteiro idêntico após normalizar (ExpRate)
    cer            distância de edição por tokens LaTeX / tokens da referência (bloco inteiro;
                   "micro" = soma das distâncias / soma dos tokens; "macro" = média por amostra)
    cer_linhas     fidelidade do conteúdo SEM depender da ordem: emparelhamento ótimo (húngaro)
                   entre linhas da saída e da referência; erros = distâncias dos pares + tokens das
                   linhas sem par
    ordem          entre os pares bons (distância normalizada <= --limiar-par), fração que segue a
                   sequência da referência (maior subsequência crescente / nº de pares). Amostras
                   com ordem_ambigua ficam de fora
    sobrecorrecao  para cada erro do aluno (manifesto: erros_aluno), olha a linha emparelhada e,
                   se ela não decidir, a saída inteira (linhas fundidas ou partidas pelo modelo):
                       preservado[_fora_do_par]      contém o `escrito` fora de um `correto`
                       sobrecorrigido[_fora_do_par]  contém o `correto` e não o `escrito`, e o
                                     `correto` aparece na saída mais vezes que no rótulo
                       outro           a linha tem par, mas nenhum dos trechos (erro de leitura)
                       linha_ausente   sem par e sem nenhum dos trechos na saída
                   Os trechos comparam só conteúdo (sem &, \\\\, \\hline, \\underline) e respeitam a
                   fronteira dos números ('16' não casa dentro de '166').
                   Se só houver linhas_com_erro (sem trechos), conta linha idêntica como preservada.
    custo          tentativas, tempo e tokens por amostra; horas de GPU (× --preco-gpu-hora)

Saídas em --saida: resumo.md, resumo.json, por_amostra.csv, pares_linhas.csv (com coluna
`tipo_erro` vazia, para classificar os erros do leitor à mão: sintaxe / estrutura /
texto_denuncia / so_imagem) e erros_aluno.csv.
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from comum import RAIZ, amostras_do_manifesto, ler_jsonl
from normalizador import VERSAO_NORMALIZADOR, normalizar_linhas, normalizar_tokens, tokenizar, texto
from validador import distancia_edicao

GRUPOS = {  # relatórios separados: nome -> função da amostra
    "n_imagens>1": lambda s: (s.get("n_imagens") or 0) > 1,
    "layout_colunas": lambda s: bool(s.get("layout_colunas")),
    "tem_marca_professor": lambda s: bool(s.get("tem_marca_professor")),
    "questao_objetiva": lambda s: bool(s.get("questao_objetiva")),
    "com_rasura": lambda s: bool(s.get("linhas_com_rasura")),
    "com_complementar": lambda s: bool(s.get("linhas_complementares")),
    "com_erro_aluno": lambda s: bool(s.get("linhas_com_erro") or s.get("erros_aluno")),
}


# ------------------------------------------------------------------ emparelhamento de linhas

def emparelhar(saida: list[list[str]], ref: list[list[str]]):
    """Emparelhamento ótimo por distância de edição. Devolve [(i_ref, j_saida, dist, dist_norm)]."""
    if not saida or not ref:
        return []
    D = np.array([[distancia_edicao(r, o) for o in saida] for r in ref], dtype=float)
    N = np.array([[max(len(r), len(o), 1) for o in saida] for r in ref], dtype=float)
    lin, col = linear_sum_assignment(D / N)
    return [(int(i), int(j), int(D[i, j]), float(D[i, j] / N[i, j])) for i, j in zip(lin, col)]


def maior_subseq_crescente(xs: list[int]) -> int:
    import bisect
    caudas = []
    for x in xs:
        k = bisect.bisect_left(caudas, x)
        caudas[k:k + 1] = [x]
    return len(caudas)


SEPARADORES = {"&", "\\\\", r"\hline", r"\underline"}  # forma de armar a conta, não conteúdo
BARRA = "<barra>"  # \hline ou \underline: a barra de resultado de uma conta armada


def _so_conteudo(toks: list[str], barra: bool = False) -> tuple[list[str], set[int]]:
    r"""Tira a estrutura que não é conteúdo do aluno, para comparar trechos de erro: '&', '\\',
    \hline, \underline, \cline{…}, \begin/\end e a especificação de colunas do array.
    Assim '582 & 16' dentro de um array casa com '582 16' numa linha solta, e '\hline 1290' com
    '\underline{1290}'. \overline fica: numa dízima ele é conteúdo (5,43\overline{7} ≠ 5,437).

    Com barra=True, \hline e \underline viram o marcador BARRA (o mesmo para os dois): '\hline 1290'
    é o RESULTADO de uma conta e só casa com um 1290 logo depois de uma barra, não com o 1290 que
    abre a conta seguinte (P04_Q2 no Qwen4: as contas numa linha só, o 1296 do resultado e o 1290
    da soma lado a lado).

    Devolve (tokens, quebras): quebras são as posições onde havia um separador antes do token,
    para que dois números de células vizinhas não pareçam um número só."""
    out, quebras, i = [], set(), 0
    while i < len(toks):
        t = toks[i]
        pula = 0
        if t == r"\cline" or t.startswith(r"\begin{array"):
            j = i + 1
            if j < len(toks) and toks[j] == "{":
                while j < len(toks) and toks[j] != "}":
                    j += 1
                j += 1
            pula = j - i
        elif barra and t in (r"\hline", r"\underline"):
            quebras.add(len(out))
            out.append(BARRA)
            i += 2 if t == r"\underline" and i + 1 < len(toks) and toks[i + 1] == "{" else 1
            continue
        elif t in SEPARADORES or t.startswith((r"\begin{", r"\end{")):
            pula = 1
        if pula:
            quebras.add(len(out))
            i += pula
            continue
        out.append(t)
        i += 1
    return out, quebras


def _digito(t: str | None) -> bool:
    return t is not None and t.isdigit()


def ocorrencias(seq: list[str], trecho: list[str], quebras: set[int] = frozenset()) -> list[int]:
    """Posições onde `trecho` aparece em `seq`, respeitando a fronteira dos números: '16' não casa
    dentro de '166' nem de '216' (os dígitos são tokens separados), salvo se houver uma quebra
    (separador de célula ou de linha) entre eles."""
    n = len(trecho)
    if n == 0:
        return []
    res = []
    for k in range(len(seq) - n + 1):
        if seq[k:k + n] != trecho:
            continue
        colado_antes = k > 0 and k not in quebras and _digito(seq[k - 1]) and _digito(trecho[0])
        colado_depois = (k + n < len(seq) and k + n not in quebras
                         and _digito(seq[k + n]) and _digito(trecho[-1]))
        if not (colado_antes or colado_depois):
            res.append(k)
    return res


def contem(seq: list[str], trecho: list[str], quebras: set[int] = frozenset()) -> bool:
    return bool(ocorrencias(seq, trecho, quebras))


def contem_escrito(seq: list[str], esc: list[str], cor: list[str], quebras: set[int] = frozenset()) -> bool:
    """`esc` (o que o aluno escreveu) aparece em `seq` sem estar inteiro dentro de um `cor` (a forma
    certa). Necessário quando o trecho errado está contido no certo: '3a + b' dentro de '-3a + b'
    é a versão CORRIGIDA, não a do aluno."""
    # posições de seq ocupadas por alguma ocorrência da forma certa
    dentro_do_correto = set()
    for k in (ocorrencias(seq, cor, quebras) if cor else []):
        dentro_do_correto.update(range(k, k + len(cor)))
    # basta uma ocorrência do escrito com pelo menos um token fora da forma certa
    for k in ocorrencias(seq, esc, quebras):
        posicoes = set(range(k, k + len(esc)))
        if not posicoes <= dentro_do_correto:
            return True
    return False


def classificar_erro(esc: list[str], cor: list[str], linha_par: list[str] | None,
                     saida: list[list[str]], ref: list[list[str]] | None = None) -> str:
    """Primeiro na linha emparelhada; se ela não decidir, na saída inteira (o modelo pode fundir ou
    partir linhas, e o emparelhamento ligar a linha do erro a outra coisa).

    Os trechos chegam com a barra de conta (BARRA) quando o rótulo a tem. Em cada lugar, a
    comparação estrita (com a barra) decide primeiro; só se ela não decidir vale a frouxa (sem a
    barra), para o modelo que escreve o número certo do aluno mas arma a conta de outro jeito.

    Com `ref` (as linhas do rótulo), o `correto` só prova sobrecorreção se aparecer na saída MAIS
    vezes do que no próprio rótulo: quando o aluno escreveu o trecho certo em outra linha (P13_Q5:
    copia (2x+5)/4 na linha 1 e escreve (2x-5)/4 na linha 7), a ocorrência na saída é a cópia
    legítima, não uma correção, e o emparelhamento pode ter ligado a linha do erro à linha certa."""
    esc_f, cor_f = _sem_barra(esc), _sem_barra(cor)
    tudo = [t for l in saida for t in l + ["\\\\"]]
    tudo_ref = [t for l in (ref or []) for t in l + ["\\\\"]]

    def excede(c: list[str], barra: bool) -> bool:
        """O `correto` aparece na saída inteira mais vezes do que no rótulo inteiro."""
        if not ref:
            return True
        s_out, q_out = _so_conteudo(tudo, barra=barra)
        s_ref, q_ref = _so_conteudo(tudo_ref, barra=barra)
        return len(ocorrencias(s_out, c, q_out)) > len(ocorrencias(s_ref, c, q_ref))

    for alvo, sufixo in ((linha_par, ""), (tudo, "_fora_do_par")):
        if alvo is None:
            continue
        for barra, e, c in ((True, esc, cor), (False, esc_f, cor_f)):
            seq, q = _so_conteudo(alvo, barra=barra)
            if contem_escrito(seq, e, c, q):
                return "preservado" + sufixo
            if c and contem(seq, c, q) and excede(c, barra):
                return "sobrecorrigido" + sufixo
    return "linha_ausente" if linha_par is None else "outro"


def _sem_barra(toks: list[str]) -> list[str]:
    return [t for t in toks if t != BARRA]


def norm_trecho(latex: str) -> list[str]:
    return normalizar_tokens(tokenizar(latex))


def avaliar_amostra(s: dict, pred: dict, rotulo: str, limiar: float) -> tuple[dict, list, list]:
    ref, out = normalizar_linhas(rotulo), normalizar_linhas(pred.get("latex", ""))
    out_alinhada = normalizar_linhas(pred.get("latex", ""), manter_alinhamento=True)  # para os trechos
    ref_alinhada = normalizar_linhas(rotulo, manter_alinhamento=True)
    ref_bloco = [t for l in ref for t in l]
    out_bloco = [t for l in out for t in l]
    d_bloco = distancia_edicao(out_bloco, ref_bloco)
    n_ref = sum(len(l) for l in ref)
    pares = emparelhar(out, ref)
    com_par_ref = {i for i, _, _, _ in pares}
    com_par_out = {j for _, j, _, _ in pares}
    err_linhas = (sum(d for _, _, d, _ in pares) + sum(len(ref[i]) for i in range(len(ref)) if i not in com_par_ref)
                  + sum(len(out[j]) for j in range(len(out)) if j not in com_par_out))
    bons = sorted((i, j) for i, j, _, dn in pares if dn <= limiar)
    ordem = None if s.get("ordem_ambigua") or not bons else maior_subseq_crescente([j for _, j in bons]) / len(bons)

    complementares = set(s.get("linhas_complementares") or [])  # números de linha, a partir de 1
    par_de = {i: (j, d, dn) for i, j, d, dn in pares}
    linhas_csv = []
    for i, l in enumerate(ref):
        j, d, dn = par_de.get(i, (None, len(l), 1.0))
        linhas_csv.append({"linha_ref": i + 1, "linha_saida": None if j is None else j + 1, "dist": d,
                           "n_ref": len(l), "dist_norm": round(dn, 4),
                           "tipo_linha": "complementar" if i + 1 in complementares else "resposta",
                           "ref": texto(l), "saida": "" if j is None else texto(out[j]), "tipo_erro": ""})

    erros = []
    detalhados = s.get("erros_aluno") or []
    linhas_erro = [e["linha"] for e in detalhados] or list(s.get("linhas_com_erro") or [])
    for k, n in enumerate(linhas_erro):
        e = detalhados[k] if detalhados else {}
        i = n - 1
        linha_out = out_alinhada[par_de[i][0]] if i in par_de else None
        if e.get("escrito"):
            esc = _so_conteudo(norm_trecho(e["escrito"]), barra=True)[0]
            cor = _so_conteudo(norm_trecho(e.get("correto", "")), barra=True)[0]
            cls = classificar_erro(esc, cor, linha_out, out_alinhada, ref_alinhada)
        elif linha_out is None:
            cls = "linha_ausente"
        else:
            cls = "preservado" if out[par_de[i][0]] == ref[i] else "indeterminado"
        erros.append({"linha": n, "escrito": e.get("escrito", ""), "correto": e.get("correto", ""),
                      "classe": cls})

    m = {"compila": bool(pred.get("compila")), "exato": out == ref,
         "dist": d_bloco, "n_ref": n_ref, "cer": d_bloco / max(n_ref, 1),
         "err_linhas": err_linhas, "cer_linhas": err_linhas / max(n_ref, 1),
         "n_linhas_ref": len(ref), "n_linhas_saida": len(out), "ordem": ordem,
         "tentativas": pred.get("tentativas", 1), "segundos": pred.get("segundos_total", pred.get("segundos", 0)),
         "tokens_saida": pred.get("tokens_saida_total", pred.get("tokens_saida", 0)),
         "truncado": bool(pred.get("truncado")), "sem_resposta": bool(pred.get("raciocinio_incompleto"))}
    return m, linhas_csv, erros


# ------------------------------------------------------------------ agregação e testes

def carregar_predicoes(pasta: Path) -> dict[str, dict]:
    """Predições por amostra; raciocínio sem fim vira 'sem resposta' (também nas gravadas antes da correção)."""
    com_raciocinio = False
    for meta in pasta.glob("meta_*.json"):
        com_raciocinio |= bool((json.loads(meta.read_text(encoding="utf-8")).get("leitor") or {}).get("raciocinio"))
    preds = {}
    for p in ler_jsonl(pasta / "predicoes.jsonl"):
        if "raciocinio_incompleto" not in p:
            p["raciocinio_incompleto"] = com_raciocinio and not p.get("raciocinio")
        if p["raciocinio_incompleto"]:
            p.update(latex="", compila=False, extracao="sem_resposta")
        preds[p["amostra_id"]] = p
    return preds


def mcnemar_exato(a: list[bool], b: list[bool]) -> dict:
    """Teste de McNemar exato (binomial) para resultados pareados."""
    so_a = sum(x and not y for x, y in zip(a, b))
    so_b = sum(y and not x for x, y in zip(a, b))
    n = so_a + so_b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(so_a, so_b) + 1)) / 2 ** n)
    return {"so_primeiro": so_a, "so_segundo": so_b, "p": p}


def agregar(ms: list[dict], erros: list[dict], preco: float | None) -> dict:
    if not ms:
        return {"n": 0}
    soma = lambda k: sum(m[k] for m in ms)
    ordens = [m["ordem"] for m in ms if m["ordem"] is not None]
    cls = defaultdict(int)
    for e in erros:
        cls[e["classe"]] += 1
    n_err = len(erros)
    gpu_h = soma("segundos") / 3600
    r = {"n": len(ms), "compila": soma("compila") / len(ms), "exato": soma("exato") / len(ms),
         "cer_micro": soma("dist") / max(soma("n_ref"), 1), "cer_macro": float(np.mean([m["cer"] for m in ms])),
         "cer_linhas_micro": soma("err_linhas") / max(soma("n_ref"), 1),
         "ordem": float(np.mean(ordens)) if ordens else None, "n_ordem": len(ordens),
         "tentativas_media": soma("tentativas") / len(ms),
         "com_nova_tentativa": sum(m["tentativas"] > 1 for m in ms),
         "truncados": soma("truncado"), "sem_resposta": soma("sem_resposta") / len(ms),
         "segundos_media": soma("segundos") / len(ms), "tokens_saida_media": soma("tokens_saida") / len(ms),
         "gpu_horas": gpu_h, "custo": gpu_h * preco if preco else None,
         "erros_aluno": n_err, **{f"erros_{k}": v for k, v in cls.items()},
         "sobrecorrecao": (cls["sobrecorrigido"] + cls["sobrecorrigido_fora_do_par"]) / n_err if n_err else None,
         "preservacao": (cls["preservado"] + cls["preservado_fora_do_par"]) / n_err if n_err else None}
    return r


def margem95(p: float, n: int) -> float:
    return 1.96 * math.sqrt(p * (1 - p) / n) if n else float("nan")


def fmt(v, pct=False):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.1%}" if pct else f"{v:.3f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifesto", type=Path, default=RAIZ / "dataset" / "manifesto.jsonl")
    ap.add_argument("--split", choices=["dev", "teste"], required=True)
    ap.add_argument("--pred", action="append", required=True, help="nome=pasta_de_predicoes (repetível)")
    ap.add_argument("--saida", type=Path, required=True)
    ap.add_argument("--limiar-par", type=float, default=0.5,
                    help="distância normalizada máxima para um par de linhas contar na ordem")
    ap.add_argument("--preco-gpu-hora", type=float, default=None,
                    help="preço de uma GPU equivalente em nuvem (por hora) para o custo")
    a = ap.parse_args()
    dataset = a.manifesto.parent

    preds = {}
    for item in a.pred:
        nome, pasta = item.split("=", 1)
        preds[nome] = carregar_predicoes(Path(pasta))

    amostras = [s for s in amostras_do_manifesto(a.manifesto, a.split) if s.get("rotulo")]
    comuns = [s for s in amostras if all(s["amostra_id"] in p for p in preds.values())]
    faltam = {n: len(amostras) - sum(s["amostra_id"] in p for s in amostras) for n, p in preds.items()}
    if any(faltam.values()):
        print(f"AVISO: amostras sem predição (ficam fora da comparação pareada): {faltam}")

    a.saida.mkdir(parents=True, exist_ok=True)
    por_amostra, todas_linhas, todos_erros = [], [], []
    res = defaultdict(dict)  # pipeline -> amostra_id -> (m, erros)
    for s in comuns:
        rot = (dataset / s["rotulo"]).read_text(encoding="utf-8")
        for nome, p in preds.items():
            m, linhas, erros = avaliar_amostra(s, p[s["amostra_id"]], rot, a.limiar_par)
            res[nome][s["amostra_id"]] = (m, erros)
            por_amostra.append({"pipeline": nome, "amostra_id": s["amostra_id"], "materia": s.get("materia", ""),
                                **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}})
            todas_linhas += [{"pipeline": nome, "amostra_id": s["amostra_id"], **l} for l in linhas]
            todos_erros += [{"pipeline": nome, "amostra_id": s["amostra_id"], **e} for e in erros]

    def escrever_csv(nome, linhas):
        if linhas:
            with open(a.saida / nome, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(linhas[0]))
                w.writeheader()
                w.writerows(linhas)
    escrever_csv("por_amostra.csv", por_amostra)
    escrever_csv("pares_linhas.csv", todas_linhas)
    escrever_csv("erros_aluno.csv", todos_erros)

    def resumo_de(filtro):
        return {nome: agregar([m for sid, (m, _) in r.items() if filtro(sid)],
                              [e for sid, (_, es) in r.items() if filtro(sid) for e in es], a.preco_gpu_hora)
                for nome, r in res.items()}

    por_id = {s["amostra_id"]: s for s in comuns}
    resumo = {"geral": resumo_de(lambda sid: True)}
    for g, f in GRUPOS.items():
        resumo[g] = resumo_de(lambda sid, f=f: f(por_id[sid]))
    for mat in sorted({s.get("materia", "") for s in comuns}):
        resumo[f"materia={mat or '?'}"] = resumo_de(lambda sid, mat=mat: por_id[sid].get("materia", "") == mat)

    # CER por tipo de linha (resposta x conta complementar)
    por_tipo = defaultdict(lambda: [0, 0])
    for l in todas_linhas:
        k = (l["pipeline"], l["tipo_linha"])
        por_tipo[k][0] += l["dist"]
        por_tipo[k][1] += l["n_ref"]

    testes = {}
    ids = [s["amostra_id"] for s in comuns]
    for p1, p2 in combinations(preds, 2):
        testes[f"{p1} x {p2}"] = {
            c: mcnemar_exato([res[p1][i][0][c] for i in ids], [res[p2][i][0][c] for i in ids])
            for c in ("exato", "compila")}

    with open(a.saida / "resumo.json", "w", encoding="utf-8") as f:
        json.dump({"split": a.split, "n_amostras": len(comuns), "normalizador": VERSAO_NORMALIZADOR,
                   "limiar_par": a.limiar_par, "predicoes": dict(p.split("=", 1) for p in a.pred),
                   "resumo": resumo, "cer_por_tipo_linha": {f"{k[0]}|{k[1]}": v[0] / max(v[1], 1)
                                                             for k, v in por_tipo.items()},
                   "mcnemar": testes}, f, ensure_ascii=False, indent=2)

    # ---------------------------------------------------------------- resumo.md
    L = [f"# Avaliação — split `{a.split}`", "",
         f"{len(comuns)} amostras com rótulo e predição em todos os pipelines. "
         f"Normalizador v{VERSAO_NORMALIZADOR}; limiar de par {a.limiar_par}.", ""]
    colunas = [("n", "n", False), ("sem_resposta", "sem resposta", True), ("compila", "compila", True),
               ("exato", "exato (ExpRate)", True),
               ("cer_micro", "CER bloco", True), ("cer_linhas_micro", "CER linhas (sem ordem)", True),
               ("ordem", "ordem", True), ("sobrecorrecao", "sobrecorreção", True),
               ("preservacao", "erros preservados", True), ("tentativas_media", "tentativas", False),
               ("segundos_media", "s/amostra", False), ("gpu_horas", "GPU·h", False), ("custo", "custo", False)]
    for grupo, r in resumo.items():
        if not any(v.get("n") for v in r.values()):
            continue
        L += [f"## {grupo}", "", "| pipeline | " + " | ".join(c[1] for c in colunas) + " |",
              "|---" * (len(colunas) + 1) + "|"]
        for nome, v in r.items():
            L.append(f"| {nome} | " + " | ".join(fmt(v.get(c[0]), c[2]) for c in colunas) + " |")
        L.append("")
    g = resumo["geral"]
    L += ["## Margem de erro (95%, aproximação normal) do acerto exato", ""]
    for nome, v in g.items():
        if v.get("n"):
            L.append(f"- {nome}: {v['exato']:.1%} ± {margem95(v['exato'], v['n']):.1%}")
    L += ["", "## CER por tipo de linha", "", "| pipeline | resposta | complementar |", "|---|---|---|"]
    for nome in preds:
        rr, cc = por_tipo.get((nome, "resposta")), por_tipo.get((nome, "complementar"))
        L.append(f"| {nome} | {fmt(rr[0] / max(rr[1], 1), True) if rr else '—'} | "
                 f"{fmt(cc[0] / max(cc[1], 1), True) if cc else '—'} |")
    L += ["", "## McNemar exato (pareado)", "", "| comparação | métrica | só o 1º acerta | só o 2º acerta | p |",
          "|---|---|---|---|---|"]
    for par, t in testes.items():
        for c, v in t.items():
            L.append(f"| {par} | {c} | {v['so_primeiro']} | {v['so_segundo']} | {v['p']:.4f} |")
    (a.saida / "resumo.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
