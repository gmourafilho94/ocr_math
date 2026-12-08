"""Raciocínio sem fim (limite de tokens antes do `</think>`) é 'sem resposta', nunca transcrição."""
import json

from avaliar import carregar_predicoes
from gerar_rascunhos import registro_resposta
from leitor import Resposta, separar_raciocinio
from loop_validador import disparou


def test_separar_com_fim():
    assert separar_raciocinio("pensa\n</think>\n\\begin{align*}x\\end{align*}", True) == (
        "\\begin{align*}x\\end{align*}", "pensa", False)


def test_separar_sem_fim_com_raciocinio_ligado():
    # o rascunho de align* dentro do raciocínio NÃO pode virar resposta
    texto, rac, incompleto = separar_raciocinio("Let's look again \\begin{align*}x\\end{align*} Let's", True)
    assert (texto, incompleto) == ("", True) and "align*" in rac


def test_separar_sem_raciocinio():
    assert separar_raciocinio("\\begin{align*}x\\end{align*}") == ("\\begin{align*}x\\end{align*}", "", False)


def test_registro_sem_resposta_nao_dispara_nova_tentativa():
    r = Resposta("", "pensamento longo", 10, 32768, 1.0, {"truncado": True, "raciocinio_incompleto": True})
    reg = registro_resposta(r, "katex")  # não chega a compilar nada
    assert reg["latex"] == "" and reg["compila"] is False and reg["extracao"] == "sem_resposta"
    assert disparou(reg, ["compilacao", "formato"]) is None


def test_predicoes_antigas_reconhecidas_pelo_meta(tmp_path):
    (tmp_path / "meta_1.json").write_text(json.dumps({"leitor": {"raciocinio": True}}))
    linhas = [{"amostra_id": "A", "raciocinio": "", "latex": "texto do raciocínio", "compila": True},
              {"amostra_id": "B", "raciocinio": "ok", "latex": "x", "compila": True}]
    (tmp_path / "predicoes.jsonl").write_text("".join(json.dumps(l) + "\n" for l in linhas))
    p = carregar_predicoes(tmp_path)
    assert p["A"]["raciocinio_incompleto"] and p["A"]["latex"] == "" and not p["A"]["compila"]
    assert not p["B"]["raciocinio_incompleto"] and p["B"]["latex"] == "x"


def test_sem_raciocinio_nada_muda(tmp_path):
    (tmp_path / "meta_1.json").write_text(json.dumps({"leitor": {"raciocinio": False}}))
    (tmp_path / "predicoes.jsonl").write_text(json.dumps({"amostra_id": "A", "raciocinio": "", "latex": "x"}) + "\n")
    assert carregar_predicoes(tmp_path)["A"]["latex"] == "x"


# ---- papel do prompt (ablação de 08/12) ----

def test_conversa_inicial_usuario_igual_a_de_sempre():
    from leitor import conversa_inicial
    assert conversa_inicial("P", ["a.png"]) == [{"papel": "usuario", "imagens": ["a.png"], "texto": "P"}]


def test_conversa_inicial_sistema_separa_prompt_e_imagens():
    from leitor import conversa_inicial
    c = conversa_inicial("P", ["a.png", "b.png"], "sistema")
    assert c == [{"papel": "sistema", "texto": "P"},
                 {"papel": "usuario", "imagens": ["a.png", "b.png"], "texto": ""}]


def test_escada_da_ablacao_termina_no_v1():
    """A0 ⊂ A1 ⊂ A2 ⊂ v1: cada degrau só acrescenta frases do v1, sem reescrever nenhuma."""
    from comum import RAIZ
    v1 = (RAIZ / "prompts" / "leitor_v1.txt").read_text(encoding="utf-8")
    linhas_v1 = set(v1.splitlines())
    regras_anteriores = set()
    for nome in ("ablacao_a0", "ablacao_a1", "ablacao_a2", "leitor_v1"):
        atual = set((RAIZ / "prompts" / f"{nome}.txt").read_text(encoding="utf-8").splitlines())
        assert atual - linhas_v1 <= {"Transcreva para LaTeX o que o aluno escreveu."}, nome  # só o A0 tira o EXATAMENTE
        regras = {l for l in atual if l[:2].rstrip(".").isdigit()}
        assert regras > regras_anteriores or nome == "ablacao_a0", nome  # cada degrau acrescenta regras
        regras_anteriores = regras
