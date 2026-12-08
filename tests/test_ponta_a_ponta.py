"""Dataset sintético -> preparar_dataset -> pipeline 1 e 2 (leitor simulado) -> avaliar."""
import json
import subprocess
import sys

from PIL import Image

from conftest import RAIZ
from comum import ler_jsonl

ROTULO = "\\begin{align*}\n\\text{a)}\\quad \\vec{BA} = \\langle 1, -4, 2 \\rangle \\\\\n= \\sqrt{21}\n\\end{align*}\n"


def caixa(rid, rotulo, x, y, w, h, questao, marca=False, objetiva=False):
    base = {"id": rid, "original_width": 1000, "original_height": 2000, "to_name": "image"}
    v = {"x": x, "y": y, "width": w, "height": h, "rotation": 0}
    r = [{**base, "type": "rectanglelabels", "from_name": "label", "value": {**v, "rectanglelabels": [rotulo]}},
         {**base, "type": "textarea", "from_name": "questao", "value": {**v, "text": [questao]}}]
    escolhas = ["tem_marca_professor"] * marca + ["questao_objetiva"] * objetiva
    if escolhas:
        r.append({**base, "type": "choices", "from_name": "marca", "value": {**v, "choices": escolhas}})
    return r


def rodar(*args):
    r = subprocess.run([sys.executable, *args], cwd=RAIZ, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout + r.stderr


def test_ponta_a_ponta(tmp_path, motor):
    ds = tmp_path / "dataset"
    (ds / "originais").mkdir(parents=True)
    (ds / "rotulos").mkdir()
    for pag in (1, 2):
        Image.new("RGB", (1000, 2000), "white").save(ds / "originais" / f"P90_pag{pag}.jpg")
    (ds / "provas.csv").write_text("prova_id,aluno_id,materia,split\nP90,A01,calculo_vetorial,dev\n")
    itens = ["Q1a", "Q1b", "Q1c", "Q2"]
    for q in itens[:-1]:
        (ds / "rotulos" / f"P90_{q}.tex").write_text(ROTULO.replace("a)", q[-1] + ")"))
    (ds / "rotulos" / "P90_Q2.tex").write_text(ROTULO)
    res1 = (caixa("e1", "enunciado", 5, 2, 90, 5, "Q1") + caixa("p1", "pergunta", 5, 8, 90, 3, "Q1a")
            + caixa("r1", "resposta", 5, 12, 90, 20, "Q1a", marca=True)
            + caixa("e1b", "enunciado", 5, 33, 90, 2, "Q1b")   # linha do item (P01, P18): enunciado próprio
            + caixa("p2", "pergunta", 5, 35, 90, 3, "Q1b") + caixa("r2", "resposta", 5, 40, 90, 20, "Q1b")
            + caixa("p3", "pergunta", 5, 62, 90, 3, "Q1c") + caixa("r3", "resposta", 5, 66, 90, 20, "Q1c")
            + caixa("r3", "resposta", 5, 66, 90, 20, "Q1c")[:0]  # (sem duplicata real)
            + caixa("p4", "pergunta", 5, 90, 90, 3, "Q1d")    # Q1d em branco
            + caixa("p5", "pergunta", 5, 94, 40, 2, "Q1.5") + caixa("r5", "resposta", 50, 94, 40, 4, "Q1.5"))
    res2 = (caixa("q2e", "enunciado", 5, 2, 90, 5, "Q2", objetiva=True) + caixa("q2r", "resposta", 5, 50, 90, 10, "Q2")
            + caixa("q2c", "conta_complementar", 60, 80, 30, 10, "Q2")
            + caixa("q2i", "conta_complementar", 10, 52, 20, 5, "Q2")   # conta armada dentro da resposta
            + caixa("q1x", "resposta", 5, 10, 90, 10, "Q1c")   # continuação da Q1c na página 2
            + caixa("dup", "resposta", 5, 10, 90, 10, "Q1c"))  # duplicada de propósito
    export = [{"id": 1, "data": {"image": "/data/upload/1/09e8dcb6-P90_pag1.jpg"},
               "annotations": [{"id": 10, "result": res1, "updated_at": "2026-12-01"}]},
              {"id": 2, "data": {"image": "/data/upload/1/abcdef01-P90_pag2.jpg"},
               "annotations": [{"id": 11, "result": res2, "updated_at": "2026-12-01"}]}]
    (tmp_path / "export.json").write_text(json.dumps(export))

    out = rodar("preparar_dataset.py", str(tmp_path / "export.json"), "--dataset", str(ds))
    assert "duplicada" in out
    man = {l["amostra_id"]: l for l in ler_jsonl(ds / "manifesto.jsonl")}
    assert set(man) == {"P90_Q1a", "P90_Q1b", "P90_Q1c", "P90_Q1d", "P90_Q1.5", "P90_Q2"}
    assert man["P90_Q1.5"]["item"] == "5" and man["P90_Q1.5"]["contexto"][0]["tipo"] == "enunciado"
    assert man["P90_Q1d"]["em_branco"]
    assert man["P90_Q1a"]["tem_marca_professor"] and man["P90_Q1a"]["split"] == "dev"
    assert man["P90_Q2"]["questao_objetiva"] and not man["P90_Q1a"]["questao_objetiva"]
    assert not man["P90_Q2"]["tem_marca_professor"]  # objetiva não é marca do professor
    assert man["P90_Q1c"]["n_imagens"] == 3  # 1 na pág. 1 + 2 na pág. 2 (inclui a duplicada)
    assert [r["pagina"] for r in man["P90_Q1c"]["regioes"]] == [1, 2, 2]
    assert man["P90_Q2"]["regioes"][-1]["tipo"] == "conta_complementar"
    assert man["P90_Q2"]["n_complementares"] == 1 and len(man["P90_Q2"]["regioes_internas"]) == 1
    assert man["P90_Q1a"]["contexto"][0]["tipo"] == "enunciado"
    # item com enunciado próprio: o compartilhado (Q1) e o do item (Q1b), depois a pergunta
    assert [c["tipo"] for c in man["P90_Q1b"]["contexto"]] == ["enunciado", "enunciado", "pergunta"]
    assert [c["tipo"] for c in man["P90_Q1a"]["contexto"]] == ["enunciado", "pergunta"]
    assert (ds / "recortes" / "P90_Q1a_1.png").exists()
    with Image.open(ds / "recortes" / "P90_Q1a_1.png") as im:
        assert im.size == (900, 400)

    # campos do anotador sobrevivem a uma nova execução
    linhas = ler_jsonl(ds / "manifesto.jsonl")
    for l in linhas:
        if l["amostra_id"] == "P90_Q1a":
            l["erros_aluno"] = [{"linha": 1, "escrito": "\\langle 1, -4", "correto": "\\langle 1, 4"}]
    (ds / "manifesto.jsonl").write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in linhas))
    rodar("preparar_dataset.py", str(tmp_path / "export.json"), "--dataset", str(ds), "--sem-recortes")
    man = {l["amostra_id"]: l for l in ler_jsonl(ds / "manifesto.jsonl")}
    assert man["P90_Q1a"]["erros_aluno"][0]["linha"] == 1

    p1, p2 = tmp_path / "p1", tmp_path / "p2"
    comum = ["--manifesto", str(ds / "manifesto.jsonl"), "--split", "dev", "--backend", "simulado", "--motor", motor]
    out1 = rodar("gerar_rascunhos.py", *comum, "--saida", str(p1))
    preds1 = ler_jsonl(p1 / "predicoes.jsonl")
    assert len(preds1) == 5
    falhas = [p for p in preds1 if not p["compila"]]
    assert falhas, "o simulado deveria quebrar ~1/3 dos rascunhos"
    rodar("gerar_rascunhos.py", *comum, "--saida", str(p1))  # retomada: nada a fazer
    assert len(ler_jsonl(p1 / "predicoes.jsonl")) == 5

    rodar("loop_validador.py", *comum, "--rascunhos", str(p1), "--saida", str(p2))
    preds2 = {p["amostra_id"]: p for p in ler_jsonl(p2 / "predicoes.jsonl")}
    assert all(p["compila"] for p in preds2.values())
    for f in falhas:
        assert preds2[f["amostra_id"]]["tentativas"] == 2
        assert preds2[f["amostra_id"]]["historico"][0]["latex"] == f["latex"]  # mesmo rascunho

    rodar("avaliar.py", "--manifesto", str(ds / "manifesto.jsonl"), "--split", "dev",
          "--pred", f"p1={p1}", "--pred", f"p2={p2}", "--saida", str(tmp_path / "rel"))
    r = json.loads((tmp_path / "rel" / "resumo.json").read_text())["resumo"]["geral"]
    assert r["p2"]["exato"] == 1.0 and r["p2"]["compila"] == 1.0
    assert r["p1"]["compila"] < 1.0
    assert r["p2"]["preservacao"] == 1.0

    # prompt no turno de sistema: o meta registra, e o pipeline 2 refaz a mesma conversa
    s1, s2 = tmp_path / "s1", tmp_path / "s2"
    rodar("gerar_rascunhos.py", *comum, "--saida", str(s1), "--papel-prompt", "sistema")
    meta = json.loads(next(s1.glob("meta_*.json")).read_text())
    assert meta["papel_prompt"] == "sistema"
    rodar("loop_validador.py", *comum, "--rascunhos", str(s1), "--saida", str(s2))
    assert all(p["compila"] for p in ler_jsonl(s2 / "predicoes.jsonl"))
