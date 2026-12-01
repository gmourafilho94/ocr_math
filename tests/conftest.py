import shutil
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))


def motor_disponivel():
    if shutil.which("pdflatex"):
        return "pdflatex"
    if (RAIZ / "ferramentas" / "node_modules" / "katex").exists() and shutil.which("node"):
        return "katex"
    return None


@pytest.fixture
def motor():
    m = motor_disponivel()
    if not m:
        pytest.skip("nem pdflatex nem KaTeX (npm install em ferramentas/) disponíveis")
    return m
