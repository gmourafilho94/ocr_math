"""LeitorOllama contra um servidor falso que imita a API nativa do Ollama."""
import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from leitor import LeitorOllama

PEDIDOS = []


class FalsoOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, d):
        corpo = json.dumps(d).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(corpo)))
        self.end_headers()
        self.wfile.write(corpo)

    def do_GET(self):
        if self.path == "/api/version":
            self._json({"version": "0.40.19"})
        elif self.path == "/api/tags":
            self._json({"models": [{"name": "qwen3.5:35b-a3b", "digest": "abc123",
                                    "details": {"quantization_level": "Q4_K_M", "parameter_size": "36.0B"}}]})

    def do_POST(self):
        corpo = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        PEDIDOS.append(corpo)
        self._json({"message": {"role": "assistant", "content": "```latex\n\\begin{align*}\nx=1\n\\end{align*}\n```",
                                "thinking": "pensando" if corpo["think"] else ""},
                    "done_reason": "stop", "prompt_eval_count": 900, "eval_count": 20,
                    "total_duration": 2_000_000_000, "load_duration": 1_000_000_000})


@pytest.fixture
def servidor():
    s = HTTPServer(("127.0.0.1", 0), FalsoOllama)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def test_pedido_e_resposta(servidor, tmp_path):
    img = tmp_path / "r.png"
    Image.new("RGB", (10, 10), "white").save(img)
    PEDIDOS.clear()
    leitor = LeitorOllama(url=servidor, raciocinio=True)
    assert leitor.descricao["digest"] == "abc123" and leitor.descricao["quantizacao"] == "Q4_K_M"
    conversa = [{"papel": "usuario", "imagens": [img, img], "texto": "prompt fixo"},
                {"papel": "assistente", "texto": "anterior"},
                {"papel": "usuario", "texto": "erro"}]
    r = leitor.gerar(conversa)
    p = PEDIDOS[0]
    assert p["model"] == "qwen3.5:35b-a3b" and p["stream"] is False and p["think"] is True
    assert p["options"]["temperature"] == 0 and p["options"]["num_ctx"] == 32768
    assert [m["role"] for m in p["messages"]] == ["user", "assistant", "user"]
    assert base64.b64decode(p["messages"][0]["images"][1]) == img.read_bytes()
    assert "images" not in p["messages"][1]
    assert r.raciocinio == "pensando" and r.tokens_entrada == 900 and r.extra["segundos_carga"] == 1.0


def test_transcrever_prompt_fixo(servidor, tmp_path):
    img = tmp_path / "r.png"
    Image.new("RGB", (10, 10), "white").save(img)
    prompt = tmp_path / "p.txt"
    prompt.write_text("PROMPT FIXO")
    PEDIDOS.clear()
    t = LeitorOllama(url=servidor).com_prompt(prompt).transcrever([img])
    assert PEDIDOS[0]["messages"][0]["content"] == "PROMPT FIXO"
    assert t.latex == "\\begin{align*}\nx=1\n\\end{align*}" and t.extracao == "align*"
