"""Teste de fumaça do leitor: carga, memória, tempo, determinismo, várias imagens, prompt fixo.

    python fumaca_qwen.py --modelo ~/modelos/Qwen3.5-35B-A3B [--imagens a.png b.png]
    python fumaca_qwen.py --modelo ~/modelos/Qwen4-35B-A3B --codigo-remoto      (Qwen4: venv do requirements-gpu-qwen4.txt)
    python fumaca_qwen.py --backend ollama --url http://HOST:11434     (experimento à parte)

Sem --imagens, desenha duas imagens sintéticas (texto digitado, não manuscrito: o objetivo é
testar o encanamento, não a qualidade da leitura). Com imagens reais, use recortes anonimizados.

Casos:
    uma_imagem     prompt curto + 1 imagem, raciocínio desligado
    repeticao      o mesmo pedido de novo: tempo sem a carga, e a saída é IGUAL? (determinismo)
    duas_imagens   o modelo cita o conteúdo das DUAS imagens?
    raciocinio     raciocínio ligado: quantos tokens a mais, quanto tempo
    prompt_fixo    leitor.transcrever() com o prompt do pipeline 1: sai um align* que compila?
"""

import argparse
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from comum import RAIZ, metadados_execucao
from leitor import criar_leitor
from validador import compilar


def imagem_sintetica(texto: str, destino: Path) -> Path:
    im = Image.new("RGB", (900, 300), "white")
    d = ImageDraw.Draw(im)
    try:
        fonte = ImageFont.truetype("DejaVuSans.ttf", 48)
    except OSError:
        fonte = ImageFont.load_default()
    d.text((30, 110), texto, fill="black", font=fonte)
    im.save(destino)
    return destino


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["transformers", "ollama"], default="transformers")
    ap.add_argument("--modelo", default=None, help="pasta dos pesos (transformers) ou tag (ollama)")
    ap.add_argument("--url", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    ap.add_argument("--imagens", nargs="*", type=Path)
    ap.add_argument("--codigo-remoto", action="store_true", help="trust_remote_code (Qwen4)")
    ap.add_argument("--saida", type=Path, default=Path("fumaca/fumaca.json"))
    a = ap.parse_args()
    a.saida.parent.mkdir(parents=True, exist_ok=True)

    imgs = a.imagens or [imagem_sintetica("2x + 3 = 7  =>  x = 5", a.saida.with_name("fumaca_1.png")),
                         imagem_sintetica("||<-2, 4, 1>|| = sqrt(21)", a.saida.with_name("fumaca_2.png"))]
    modelo = a.modelo or ("qwen3.5:35b-a3b" if a.backend == "ollama" else os.environ.get("MODELO", "Qwen/Qwen3.5-35B-A3B"))
    leitor = criar_leitor(a.backend, modelo=modelo, url=a.url, max_tokens=1024, salvar_confianca=True,
                          codigo_remoto=a.codigo_remoto)
    res = {"meta": metadados_execucao(), "leitor": leitor.descricao}
    print(json.dumps(leitor.descricao, ensure_ascii=False))

    def caso(nome, imagens, texto, raciocinio=False, max_tokens=1024):
        leitor.raciocinio, leitor.max_tokens = raciocinio, max_tokens
        r = leitor.gerar([{"papel": "usuario", "imagens": imagens, "texto": texto}])
        res[nome] = {"segundos": round(r.segundos, 2), "tokens_entrada": r.tokens_entrada,
                     "tokens_saida": r.tokens_saida, "tokens_por_s": round(r.tokens_saida / max(r.segundos, 1e-9), 1),
                     "raciocinio_chars": len(r.raciocinio), "resposta": r.texto, **r.extra}
        print(f"\n== {nome}: {r.segundos:.1f} s, {r.tokens_entrada} tokens de entrada "
              f"({r.extra.get('tokens_imagem', '?')} de imagem), {r.tokens_saida} de saída, "
              f"{r.extra.get('memoria_max_gb', '?')} GB máx., prob. mín. {r.extra.get('prob_min', '?')}\n{r.texto}",
              flush=True)
        return r

    pedido = "Transcreva o conteúdo da imagem para LaTeX."
    r1 = caso("uma_imagem", imgs[:1], pedido)
    r2 = caso("repeticao", imgs[:1], pedido)
    res["deterministico"] = r1.texto == r2.texto
    caso("duas_imagens", imgs[:2], "Há duas imagens. Transcreva o conteúdo de CADA uma para LaTeX, "
         "na ordem, rotulando como Imagem 1 e Imagem 2.")
    caso("raciocinio", imgs[:1], pedido, raciocinio=True, max_tokens=8192)
    leitor.raciocinio, leitor.max_tokens = False, 4096
    t = leitor.com_prompt(RAIZ / "prompts" / "leitor_v1.txt").transcrever(imgs[:1])
    latex = t.latex
    print(f"\n== prompt_fixo: {t.resposta.segundos:.1f} s\n{latex}")
    res["prompt_fixo"] = {"segundos": round(t.resposta.segundos, 2), **t.resposta.extra}
    try:
        c = compilar(latex)
        res["prompt_fixo"].update(latex=latex, compila=c.ok, erro=c.erro, motor=c.motor)
    except RuntimeError as e:  # sem pdflatex nem KaTeX no nó: registra e segue
        res["prompt_fixo"].update(latex=latex, compila=None, erro=str(e))
    print(f"\ndeterminístico: {res['deterministico']} | prompt fixo compila: "
          f"{res['prompt_fixo']['compila']} {res['prompt_fixo']['erro']}")

    a.saida.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"resultado em {a.saida}")


if __name__ == "__main__":
    main()
