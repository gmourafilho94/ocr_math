"""Funções compartilhadas: manifesto (JSONL), predições e metadados de execução."""

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parent


def ler_jsonl(caminho: Path) -> list[dict]:
    caminho = Path(caminho)
    if not caminho.exists():
        return []
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def escrever_jsonl(caminho: Path, linhas: list[dict]):
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp = caminho.with_suffix(caminho.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for l in linhas:
            f.write(json.dumps(l, ensure_ascii=False) + "\n")
    tmp.replace(caminho)


def anexar_jsonl(caminho: Path, linha: dict):
    """Uma linha por amostra, gravada assim que fica pronta: um job que cai no limite de
    tempo perde no máximo a amostra corrente (a execução seguinte retoma de onde parou)."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "a", encoding="utf-8") as f:
        f.write(json.dumps(linha, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def sha256(caminho: Path) -> str:
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


def commit_git() -> str:
    try:
        c = subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "HEAD"], capture_output=True,
                           text=True, check=True).stdout.strip()
        sujo = subprocess.run(["git", "-C", str(RAIZ), "status", "--porcelain", "--untracked-files=no"],
                              capture_output=True, text=True).stdout.strip()
        return c + ("-sujo" if sujo else "")
    except Exception:
        return commit_do_disco(RAIZ / ".git") or "desconhecido"


def commit_do_disco(git: Path) -> str | None:
    """HEAD lido direto do .git, para máquinas sem o binário do git (nós de computação de cluster).
    Sem o git não dá para saber se a árvore está suja: o sufixo `-sem-status` registra isso."""
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head + "-sem-status"
        ref = head[5:]
        if (git / ref).exists():
            return (git / ref).read_text().strip() + "-sem-status"
        for linha in (git / "packed-refs").read_text().splitlines():
            if linha.endswith(" " + ref):
                return linha.split()[0] + "-sem-status"
    except OSError:
        pass
    return None


def metadados_execucao(**extra) -> dict:
    """Configuração + ambiente: o que é preciso para reproduzir (ou desconfiar de) uma execução."""
    m = {
        "inicio": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "commit": commit_git(),
        "python": sys.version.split()[0],
        "plataforma": platform.platform(),
        "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_") and k in (
            "SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_PARTITION",
            "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK")},
        "argv": sys.argv,
    }
    m.update(extra)
    return m


def amostras_do_manifesto(manifesto: Path, split: str | None = None, ids: list[str] | None = None) -> list[dict]:
    """Amostras utilizáveis: não em branco, não descartadas, com recortes."""
    out = []
    for a in ler_jsonl(manifesto):
        if a.get("em_branco") or a.get("descartada") or not a.get("recortes"):
            continue
        if split and a.get("split") != split:
            continue
        if ids and a["amostra_id"] not in ids:
            continue
        out.append(a)
    return out
