"""O LEITOR: Qwen3.5-35B-A3B congelado, o único componente que vê a imagem.

Uso no projeto, encapsulado:  leitor.transcrever(imagens) -> Transcricao (LaTeX + medidas)
    prompt fixo (prompts/leitor_vN.txt) + recortes da resposta -> LaTeX em align*

Backends, com a mesma interface:
    transformers  OFICIAL. Pesos originais em bf16 (sem conversão nem quantização), no próprio
                  processo, com PyTorch/CUDA: a mesma pilha em que o revisor do Trabalho 2 é
                  treinado, e acesso a medidas da GPU e à confiança de cada token
    ollama        opcional (experimento à parte): o modelo servido por um Ollama com porta
                  aberta, GGUF quantizado. NÃO é o leitor avaliado
    simulado      sem modelo: devolve o próprio rótulo, às vezes com um erro de sintaxe, para
                  testar o encanamento (pipelines 1 e 2, avaliação) sem GPU

Uma conversa é uma lista de turnos {"papel": "usuario"|"assistente", "imagens": [...], "texto": str}.
Pipeline 1: um turno (prompt fixo + recortes) = transcrever(). Pipeline 2: a mesma conversa com
mais dois turnos, a resposta anterior e a mensagem de erro do validador (gerar()).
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


def separar_raciocinio(texto: str, raciocinio: bool = False) -> tuple[str, str, bool]:
    """(resposta, raciocínio, raciocínio_incompleto).

    Com o raciocínio ligado, o template já abre o `<think>` no prompt: a saída começa dentro do
    raciocínio e só tem resposta depois do `</think>`. Sem ele (limite de tokens no meio do
    raciocínio), NÃO há resposta: o texto inteiro é raciocínio, e avaliá-lo como transcrição mede
    outra coisa (dev de 04/12: CER de 3000% e `align*` de rascunho pescados de dentro do raciocínio).
    """
    if "</think>" in texto:
        r, t = texto.split("</think>", 1)
        return t.strip(), r.replace("<think>", "").strip(), False
    if raciocinio:
        return "", texto.replace("<think>", "").strip(), True
    return texto.strip(), "", False


class Leitor:
    """Base: `gerar(conversa)` é implementado por cada backend; `transcrever` é o uso do projeto."""
    prompt: str = ""

    def com_prompt(self, caminho: Path):
        self.prompt_caminho = Path(caminho)
        self.prompt = Path(caminho).read_text(encoding="utf-8")
        return self

    def transcrever(self, imagens: list, amostra: dict | None = None, prefixo: str = "") -> "Transcricao":
        """Prompt fixo + recortes (em ordem) -> LaTeX. `prefixo` só para experimentos (enunciado)."""
        conversa = [{"papel": "usuario", "imagens": list(imagens), "texto": prefixo + self.prompt}]
        r = self.gerar(conversa, amostra=amostra)
        latex, extracao = extrair_latex(r.texto)
        return Transcricao(latex, extracao, r, conversa)


@dataclass
class Transcricao:
    latex: str
    extracao: str
    resposta: Resposta
    conversa: list


def _http(url: str, corpo: dict | None = None, timeout: int = 1800) -> dict:
    dados = json.dumps(corpo).encode() if corpo is not None else None
    req = urllib.request.Request(url, data=dados, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# ------------------------------------------------------------------ transformers (oficial)

class _RegistroConfianca:
    """LogitsProcessor que não altera nada: guarda, a cada passo, a log-probabilidade do token
    mais provável e a do segundo. Na decodificação gulosa o mais provável é o escolhido, então
    isso é a confiança do modelo em cada token da saída (e a margem para a alternativa)."""

    def __init__(self):
        self.top1, self.top2 = [], []

    def __call__(self, input_ids, scores):
        import torch
        lp = torch.log_softmax(scores.float(), dim=-1)
        v = lp.topk(2, dim=-1).values[0]
        self.top1.append(float(v[0]))
        self.top2.append(float(v[1]))
        return scores


def _identidade_pesos(modelo: str) -> dict:
    """Hash do índice dos safetensors (ou do config): identifica os pesos sem ler 72 GB."""
    import hashlib as h
    p = Path(modelo).expanduser()
    for nome in ("model.safetensors.index.json", "config.json"):
        if (p / nome).exists():
            return {"pesos_sha256": h.sha256((p / nome).read_bytes()).hexdigest(), "pesos_ref": nome}
    return {"pesos_sha256": None, "pesos_ref": "id do HF (use um caminho local para fixar a revisão)"}


def _identidade_codigo_remoto(modelo: str) -> dict:
    """sha256 de cada .py da pasta do modelo: o código que o trust_remote_code executa (Qwen4: tokenizer
    e processador). Fica no meta para a execução ser reproduzível com o MESMO código."""
    import hashlib as h
    p = Path(modelo).expanduser()
    return {f.name: h.sha256(f.read_bytes()).hexdigest() for f in sorted(p.glob("*.py"))} if p.is_dir() else {}


class LeitorTransformers(Leitor):
    def __init__(self, modelo: str, raciocinio: bool = False, max_tokens: int = 4096,
                 max_pixels: int | None = None, amostrar: bool = False, seed: int = 0,
                 salvar_confianca: bool = False, codigo_remoto: bool = False):
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.raciocinio, self.max_tokens, self.amostrar, self.seed = raciocinio, max_tokens, amostrar, seed
        self.salvar_confianca = salvar_confianca
        kw = {"max_pixels": max_pixels} if max_pixels else {}
        if codigo_remoto:  # Qwen4: tokenizer/processador vêm como código na pasta do modelo (ver _identidade_codigo_remoto)
            kw["trust_remote_code"] = True
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(modelo, **kw)
        self.model = AutoModelForImageTextToText.from_pretrained(
            str(Path(modelo).expanduser()) if Path(modelo).expanduser().exists() else modelo,
            dtype=torch.bfloat16, device_map="auto",
            # Sem kernels baixados do Hub em tempo de execução (o transformers 5 liga por padrão):
            # seriam código fora das versões fixadas, e o nó de computação é offline.
            use_kernels=False)
        self.model.eval()
        torch.cuda.synchronize()
        self.segundos_carga = time.perf_counter() - t0
        self.merge = getattr(self.processor.image_processor, "merge_size", 2)
        self.descricao = {"backend": "transformers", "modelo": modelo, "dtype": "bfloat16",
                          "raciocinio": raciocinio, "max_tokens": max_tokens, "max_pixels": max_pixels,
                          "amostrar": amostrar, "seed": seed, "kernels_hub": False, "segundos_carga": round(self.segundos_carga, 1),
                          "memoria_pesos_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
                          "gpu": torch.cuda.get_device_name(0), "transformers": transformers.__version__,
                          "torch": torch.__version__, "cuda": torch.version.cuda, **_identidade_pesos(modelo),
                          "codigo_remoto": _identidade_codigo_remoto(modelo) if codigo_remoto else None}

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
        t0 = time.perf_counter()
        entradas = self.processor.apply_chat_template(
            self._mensagens(conversa), tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", enable_thinking=self.raciocinio,
        ).to(self.model.device)
        seg_preproc = time.perf_counter() - t0
        n_in = entradas["input_ids"].shape[1]
        grade = entradas.get("image_grid_thw")
        n_img = int(grade.prod(-1).sum()) // self.merge ** 2 if grade is not None else 0
        registro = _RegistroConfianca()
        gen = {"max_new_tokens": self.max_tokens, "do_sample": self.amostrar, "logits_processor": [registro]}
        if self.amostrar:  # valores recomendados no cartão do modelo
            torch.manual_seed(self.seed)
            gen.update(temperature=1.0 if self.raciocinio else 0.7,
                       top_p=0.95 if self.raciocinio else 0.8, top_k=20)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            saida = self.model.generate(**entradas, **gen)
        torch.cuda.synchronize()
        seg = time.perf_counter() - t0
        novos = saida[0, n_in:]
        bruto = self.processor.decode(novos, skip_special_tokens=False)
        bruto = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", bruto)
        texto, rac, incompleto = separar_raciocinio(bruto, self.raciocinio)
        n_out = int(novos.shape[0])
        extra = {"tokens_imagem": n_img, "segundos_preprocessamento": round(seg_preproc, 3),
                 "tokens_por_s": round(n_out / max(seg, 1e-9), 2),
                 "memoria_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                 "truncado": n_out >= self.max_tokens, "raciocinio_incompleto": incompleto}
        if not self.amostrar and registro.top1:
            import math
            p1 = [math.exp(x) for x in registro.top1]
            extra.update(logprob_media=round(sum(registro.top1) / len(registro.top1), 4),
                         prob_min=round(min(p1), 4), tokens_incertos=sum(p < 0.5 for p in p1))
            if self.salvar_confianca:  # token, prob. do escolhido, prob. da 2ª opção
                toks = [self.processor.decode([int(t)]) for t in novos]
                extra["confianca"] = [[t, round(a, 4), round(math.exp(b), 4)]
                                      for t, a, b in zip(toks, p1, registro.top2)]
        return Resposta(texto, rac, n_in, n_out, seg, extra)


# ------------------------------------------------------------------ Ollama (opcional)

class LeitorOllama(Leitor):
    """Cliente do Ollama (experimento à parte; o leitor oficial é o LeitorTransformers). Decodificação gulosa (temperature 0) e seed fixa por padrão.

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
        texto, rac, _ = separar_raciocinio(msg.get("content") or "")
        truncado = d.get("done_reason") == "length"
        return Resposta(texto, msg.get("thinking") or rac, d.get("prompt_eval_count", 0), d.get("eval_count", 0),
                        seg, {"truncado": truncado,
                              "raciocinio_incompleto": bool(self.raciocinio and truncado and not texto.strip()),
                              "segundos_servidor": round(d.get("total_duration", 0) / 1e9, 3),
                              "segundos_carga": round(d.get("load_duration", 0) / 1e9, 3)})


# ------------------------------------------------------------------ simulado

class LeitorSimulado(Leitor):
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
            "modelo", "raciocinio", "max_tokens", "max_pixels", "amostrar", "seed", "salvar_confianca",
            "codigo_remoto")})
    if backend == "ollama":
        return LeitorOllama(**{k: v for k, v in kw.items() if k in (
            "modelo", "url", "raciocinio", "max_tokens", "num_ctx", "amostrar", "seed")})
    if backend == "simulado":
        return LeitorSimulado(**kw)
    raise ValueError(backend)
