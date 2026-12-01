"""O LEITOR: Qwen3.5-35B-A3B congelado, o único componente que vê a imagem.

O modelo é usado como seria usado na prática: um servidor Ollama (contêiner com a porta aberta)
e um cliente HTTP. Prompt fixo + imagem -> LaTeX. Nada de pesos carregados neste processo.

    ollama     cliente da API nativa do Ollama (POST /api/chat), padrão
    simulado   sem servidor: devolve o próprio rótulo, às vezes com um erro de sintaxe, para
               testar o encanamento (pipelines 1 e 2, avaliação) sem GPU

Uma conversa é uma lista de turnos {"papel": "usuario"|"assistente", "imagens": [...], "texto": str}.
Pipeline 1: um turno só (prompt fixo + recortes). Pipeline 2: a mesma conversa com mais dois
turnos, a resposta anterior e a mensagem de erro do validador; a foto continua no primeiro turno.
"""

import base64
import hashlib
import json
import re
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Resposta:
    texto: str                    # resposta final (sem o raciocínio)
    raciocinio: str = ""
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


def _http(url: str, corpo: dict | None = None, timeout: int = 1800) -> dict:
    dados = json.dumps(corpo).encode() if corpo is not None else None
    req = urllib.request.Request(url, data=dados, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# ------------------------------------------------------------------ Ollama

class LeitorOllama:
    """Cliente do Ollama. Decodificação gulosa (temperature 0) e seed fixa por padrão.

    num_ctx: o padrão do Ollama é pequeno; imagens + prompt + raciocínio estouram fácil e o
    Ollama corta o INÍCIO da conversa em silêncio (some a imagem). Por isso é fixado aqui e
    `prompt_eval_count` é gravado em toda predição para conferir.
    """

    def __init__(self, modelo: str = "qwen3.5:35b-a3b", url: str = "http://localhost:11434",
                 raciocinio: bool = False, max_tokens: int = 4096, num_ctx: int = 32768,
                 amostrar: bool = False, seed: int = 0):
        self.modelo, self.url = modelo, url.rstrip("/")
        self.raciocinio, self.max_tokens, self.num_ctx = raciocinio, max_tokens, num_ctx
        self.amostrar, self.seed = amostrar, seed
        self.descricao = {"backend": "ollama", "modelo": modelo, "url": self.url, "raciocinio": raciocinio,
                          "max_tokens": max_tokens, "num_ctx": num_ctx, "amostrar": amostrar, "seed": seed,
                          **self._identificar()}

    def _identificar(self) -> dict:
        """Versão do servidor e digest do modelo: o 'qwen3.5:35b-a3b' de hoje pode não ser o de amanhã."""
        try:
            versao = _http(self.url + "/api/version", timeout=10).get("version")
            for m in _http(self.url + "/api/tags", timeout=10).get("models", []):
                if m.get("name") == self.modelo or m.get("model") == self.modelo:
                    d = m.get("details", {})
                    return {"ollama": versao, "digest": m.get("digest"),
                            "quantizacao": d.get("quantization_level"), "parametros": d.get("parameter_size")}
            return {"ollama": versao, "digest": None, "aviso": f"{self.modelo} não está no servidor (ollama pull)"}
        except OSError as e:
            raise SystemExit(f"servidor Ollama inacessível em {self.url}: {e}")

    def gerar(self, conversa, amostra: dict | None = None) -> Resposta:
        msgs = []
        for turno in conversa:
            m = {"role": "user" if turno["papel"] == "usuario" else "assistant", "content": turno["texto"]}
            if turno.get("imagens"):
                m["images"] = [base64.b64encode(Path(p).read_bytes()).decode() for p in turno["imagens"]]
            msgs.append(m)
        opcoes = {"num_predict": self.max_tokens, "num_ctx": self.num_ctx, "seed": self.seed}
        if self.amostrar:  # valores recomendados no cartão do modelo
            opcoes.update(temperature=1.0 if self.raciocinio else 0.7,
                          top_p=0.95 if self.raciocinio else 0.8, top_k=20)
        else:
            opcoes["temperature"] = 0
        t0 = time.perf_counter()
        d = _http(self.url + "/api/chat", {"model": self.modelo, "messages": msgs, "stream": False,
                                           "think": self.raciocinio, "options": opcoes})
        seg = time.perf_counter() - t0
        msg = d.get("message", {})
        texto, rac = separar_raciocinio(msg.get("content") or "")
        return Resposta(texto, msg.get("thinking") or rac, d.get("prompt_eval_count", 0), d.get("eval_count", 0),
                        seg, {"truncado": d.get("done_reason") == "length",
                              "segundos_servidor": round(d.get("total_duration", 0) / 1e9, 3),
                              "segundos_carga": round(d.get("load_duration", 0) / 1e9, 3)})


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
    if backend == "ollama":
        return LeitorOllama(**{k: v for k, v in kw.items() if k in (
            "modelo", "url", "raciocinio", "max_tokens", "num_ctx", "amostrar", "seed")})
    if backend == "simulado":
        return LeitorSimulado(**kw)
    raise ValueError(backend)
