"""Teste de fumaça do leitor (item 6 de docs/npad.md): carga, memória, tempo, várias imagens.

    python fumaca_qwen.py --modelo ~/modelos/Qwen3.5-35B-A3B [--imagens a.png b.png] [--saida fumaca.json]

Sem --imagens, desenha duas imagens sintéticas (texto digitado, não manuscrito: o objetivo é
testar o encanamento, não a qualidade da leitura). Com imagens reais do desenvolvimento, use
recortes já anonimizados.

Mede e imprime:
    tempo de carga e memória da GPU depois de carregar
    1 imagem, raciocínio desligado: tempo, tokens, memória máxima, resposta
    2 imagens no mesmo prompt: o modelo cita o conteúdo das DUAS? (pergunta explícita)
    1 imagem, raciocínio ligado: quantos tokens de raciocínio, quanto tempo
"""

import argparse
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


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
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--imagens", nargs="*", type=Path)
    ap.add_argument("--saida", type=Path, default=Path("fumaca.json"))
    a = ap.parse_args()

    import torch
    from leitor import LeitorTransformers
    from comum import metadados_execucao

    imgs = a.imagens or [imagem_sintetica("2x + 3 = 7  =>  x = 5", a.saida.with_name("fumaca_1.png")),
                         imagem_sintetica("||<-2, 4, 1>|| = sqrt(21)", a.saida.with_name("fumaca_2.png"))]
    res = {"meta": metadados_execucao(), "gpu": torch.cuda.get_device_name(0),
           "gpu_memoria_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)}
    print(f"GPU: {res['gpu']} ({res['gpu_memoria_total_gb']} GB)", flush=True)

    leitor = LeitorTransformers(a.modelo, raciocinio=False, max_tokens=1024)
    res["carga_s"] = leitor.segundos_carga
    res["memoria_apos_carga_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    res["leitor"] = leitor.descricao
    print(f"carga: {leitor.segundos_carga:.0f} s, {res['memoria_apos_carga_gb']} GB na GPU", flush=True)

    def caso(nome, imagens, texto, raciocinio, max_tokens):
        leitor.raciocinio, leitor.max_tokens = raciocinio, max_tokens
        torch.cuda.reset_peak_memory_stats()
        r = leitor.gerar([{"papel": "usuario", "imagens": imagens, "texto": texto}])
        res[nome] = {"segundos": round(r.segundos, 2), "tokens_entrada": r.tokens_entrada,
                     "tokens_saida": r.tokens_saida, "tokens_por_s": round(r.tokens_saida / max(r.segundos, 1e-9), 1),
                     "raciocinio_chars": len(r.raciocinio), "resposta": r.texto, **r.extra}
        print(f"\n== {nome}: {r.segundos:.1f} s, {r.tokens_entrada} tokens de entrada, "
              f"{r.tokens_saida} de saída, {r.extra.get('memoria_max_gb')} GB máx.\n{r.texto}", flush=True)

    caso("uma_imagem", imgs[:1], "Transcreva o conteúdo da imagem para LaTeX.", False, 512)
    caso("duas_imagens", imgs[:2], "Há duas imagens. Transcreva o conteúdo de CADA uma para LaTeX, "
         "na ordem, rotulando como Imagem 1 e Imagem 2.", False, 512)
    caso("raciocinio", imgs[:1], "Transcreva o conteúdo da imagem para LaTeX.", True, 8192)

    a.saida.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nresultado em {a.saida}")


if __name__ == "__main__":
    main()
