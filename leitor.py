"""O LEITOR: Qwen3.5-35B-A3B congelado, o único componente que vê a imagem.

Três backends com a mesma interface `gerar(conversa) -> Resposta`:

    transformers  carrega o modelo no próprio processo (padrão no NPAD: roda com o torch cu126
                  que o driver 560 dos nós aceita)
    openai        qualquer servidor compatível com a API da OpenAI (vllm serve, transformers serve);
                  útil se o vLLM rodar no NPAD (ver docs/npad.md)
    simulado      sem modelo: devolve o próprio rótulo, às vezes com um erro de sintaxe, para
                  testar o encanamento (pipelines 1 e 2, avaliação) numa máquina sem GPU

Uma conversa é uma lista de turnos {"papel": "usuario"|"assistente", "imagens": [...], "texto": str}.
No pipeline 2, a nova tentativa é a mesma conversa com mais dois turnos: a resposta anterior do
leitor e a mensagem de erro do validador. A foto continua no primeiro turno.
"""

import base64
import hashlib
import io
import json
import re
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Resposta:
    texto: str                    # resposta final (sem o raciocínio)
    raciocinio: str = ""          # conteúdo de <think>…</think>, se houver
    tokens_entrada: int = 0
    tokens_saida: int = 0
    segundos: float = 0.0
    extra: dict = field(default_factory=dict)


def extrair_latex(texto: str) -> tuple[str, str]:
    """Bloco LaTeX da resposta do modelo. Devolve (latex, como_foi_extraido)."""
    m = re.search(r"```(?:latex|tex)?\s*\n(.*?)```", texto, re.S)
    if m:
        texto = m.group(1)
    m = re.search(r"\\begin\{align\*\}.*\\end\{align\*\}", texto, re.S)
    if m:
        return m.group(0).strip(), "align*"
    return texto.strip(), "texto_inteiro"


def separar_raciocinio(texto: str) -> tuple[str, str]:
    if "</think>" in texto:
        r, t = texto.split("</think>", 1)
        return t.strip(), r.replace("<think>", "").strip()
    return texto.strip(), ""


# ------------------------------------------------------------------ transformers

class LeitorTransformers:
    def __init__(self, modelo: str, raciocinio: bool = False, max_tokens: int = 4096,
                 max_pixels: int | None = None, amostrar: bool = False, seed: int = 0):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.raciocinio, self.max_tokens, self.amostrar, self.seed = raciocinio, max_tokens, amostrar, seed
        kw = {"max_pixels": max_pixels} if max_pixels else {}
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(modelo, **kw)
        self.model = AutoModelForImageTextToText.from_pretrained(
            modelo, dtype=torch.bfloat16, device_map="auto")
        self.model.eval()
        self.segundos_carga = time.perf_counter() - t0
        self.descricao = {"backend": "transformers", "modelo": modelo, "raciocinio": raciocinio,
                          "max_tokens": max_tokens, "max_pixels": max_pixels, "amostrar": amostrar,
                          "seed": seed, "segundos_carga": round(self.segundos_carga, 1),
                          "transformers": __import__("transformers").__version__,
                          "torch": torch.__version__}

    def _mensagens(self, conversa):
        from PIL import Image
        msgs = []
        for turno in conversa:
            papel = "user" if turno["papel"] == "usuario" else "assistant"
            conteudo = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in turno.get("imagens", [])]
            conteudo.append({"type": "text", "text": turno["texto"]})
            msgs.append({"role": papel, "content": conteudo})
        return msgs

    def gerar(self, conversa, amostra: dict | None = None) -> Resposta:
        torch = self.torch
        entradas = self.processor.apply_chat_template(
            self._mensagens(conversa), tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", enable_thinking=self.raciocinio,
        ).to(self.model.device)
        n_in = entradas["input_ids"].shape[1]
        gen = {"max_new_tokens": self.max_tokens, "do_sample": self.amostrar}
        if self.amostrar:  # valores recomendados no cartão do modelo
            torch.manual_seed(self.seed)
            gen.update(temperature=1.0 if self.raciocinio else 0.7,
                       top_p=0.95 if self.raciocinio else 0.8, top_k=20)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            saida = self.model.generate(**entradas, **gen)
        torch.cuda.synchronize()
        seg = time.perf_counter() - t0
        novos = saida[0, n_in:]
        bruto = self.processor.decode(novos, skip_special_tokens=False)
        bruto = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", bruto)
        texto, rac = separar_raciocinio(bruto)
        return Resposta(texto, rac, n_in, int(novos.shape[0]), seg,
                        {"memoria_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                         "truncado": int(novos.shape[0]) >= self.max_tokens})


# ------------------------------------------------------------------ servidor OpenAI-compatível

class LeitorOpenAI:
    def __init__(self, modelo: str, url: str = "http://localhost:8000/v1", raciocinio: bool = False,
                 max_tokens: int = 4096, amostrar: bool = False, seed: int = 0):
        self.modelo, self.url, self.raciocinio = modelo, url.rstrip("/"), raciocinio
        self.max_tokens, self.amostrar, self.seed = max_tokens, amostrar, seed
        self.descricao = {"backend": "openai", "modelo": modelo, "url": url, "raciocinio": raciocinio,
                          "max_tokens": max_tokens, "amostrar": amostrar, "seed": seed}

    @staticmethod
    def _imagem_url(p):
        mime = "image/png" if str(p).endswith(".png") else "image/jpeg"
        return f"data:{mime};base64," + base64.b64encode(Path(p).read_bytes()).decode()

    def gerar(self, conversa, amostra: dict | None = None) -> Resposta:
        msgs = []
        for turno in conversa:
            papel = "user" if turno["papel"] == "usuario" else "assistant"
            conteudo = [{"type": "image_url", "image_url": {"url": self._imagem_url(p)}}
                        for p in turno.get("imagens", [])]
            conteudo.append({"type": "text", "text": turno["texto"]})
            msgs.append({"role": papel, "content": conteudo})
        corpo = {"model": self.modelo, "messages": msgs, "max_tokens": self.max_tokens, "seed": self.seed,
                 "chat_template_kwargs": {"enable_thinking": self.raciocinio}}
        if self.amostrar:
            corpo.update(temperature=1.0 if self.raciocinio else 0.7,
                         top_p=0.95 if self.raciocinio else 0.8, top_k=20)
        else:
            corpo.update(temperature=0.0)
        req = urllib.request.Request(self.url + "/chat/completions", data=json.dumps(corpo).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
        seg = time.perf_counter() - t0
        msg = d["choices"][0]["message"]
        texto, rac = separar_raciocinio(msg.get("content") or "")
        rac = msg.get("reasoning_content") or msg.get("reasoning") or rac
        u = d.get("usage", {})
        return Resposta(texto, rac, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), seg,
                        {"truncado": d["choices"][0].get("finish_reason") == "length"})


# ------------------------------------------------------------------ simulado

class LeitorSimulado:
    """Devolve o rótulo da amostra. Em ~1/3 das amostras (escolha determinística pelo id), a
    primeira resposta perde uma chave de fechamento: não compila e exercita o pipeline 2."""

    def __init__(self, dataset: Path, **_):
        self.dataset = Path(dataset)
        self.descricao = {"backend": "simulado"}

    def gerar(self, conversa, amostra: dict | None = None) -> Resposta:
        rot = (self.dataset / amostra["rotulo"]).read_text(encoding="utf-8") if amostra and amostra.get("rotulo") \
            else "\\begin{align*}\nx = 1\n\\end{align*}"
        primeira = sum(t["papel"] == "assistente" for t in conversa) == 0
        quebra = int(hashlib.md5(amostra["amostra_id"].encode()).hexdigest(), 16) % 3 == 0 if amostra else False
        if primeira and quebra and "}" in rot:
            k = rot.rfind("}", 0, rot.rfind("\\end"))
            rot = rot[:k] + rot[k + 1:]
        return Resposta(f"```latex\n{rot}\n```", "", 0, 0, 0.0)


def criar_leitor(backend: str, **kw):
    if backend == "transformers":
        return LeitorTransformers(**{k: v for k, v in kw.items() if k in (
            "modelo", "raciocinio", "max_tokens", "max_pixels", "amostrar", "seed")})
    if backend == "openai":
        return LeitorOpenAI(**{k: v for k, v in kw.items() if k in (
            "modelo", "url", "raciocinio", "max_tokens", "amostrar", "seed")})
    if backend == "simulado":
        return LeitorSimulado(**kw)
    raise ValueError(backend)
