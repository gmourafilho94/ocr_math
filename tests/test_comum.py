from comum import commit_do_disco


def test_commit_do_disco_ref_solta(tmp_path):
    (tmp_path / "refs/heads").mkdir(parents=True)
    (tmp_path / "HEAD").write_text("ref: refs/heads/main\n")
    (tmp_path / "refs/heads/main").write_text("abc123\n")
    assert commit_do_disco(tmp_path) == "abc123-sem-status"


def test_commit_do_disco_packed_refs(tmp_path):
    (tmp_path / "HEAD").write_text("ref: refs/heads/main\n")
    (tmp_path / "packed-refs").write_text("# pack-refs\ndef456 refs/heads/main\n")
    assert commit_do_disco(tmp_path) == "def456-sem-status"


def test_commit_do_disco_sem_git(tmp_path):
    assert commit_do_disco(tmp_path / "nada") is None


# ---- checagem do dataset (o dataset não vem no repositório) ----

import json  # noqa: E402

import pytest  # noqa: E402

from comum import amostras_do_manifesto  # noqa: E402


def _dataset(tmp_path, linhas, arquivos=()):
    for a in arquivos:
        (tmp_path / a).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / a).write_text("x")
    m = tmp_path / "manifesto.jsonl"
    m.write_text("".join(json.dumps(l) + "\n" for l in linhas))
    return m


AMOSTRA = {"amostra_id": "P01_Q1", "split": "dev", "recortes": ["recortes/P01_Q1_1.png"], "rotulo": "rotulos/P01_Q1.tex"}


def test_dataset_ausente(tmp_path):
    with pytest.raises(SystemExit, match="(?s)Dataset ausente.*Obter o dataset"):
        amostras_do_manifesto(tmp_path / "manifesto.jsonl", "dev")


def test_dataset_vazio(tmp_path):
    with pytest.raises(SystemExit, match="Dataset vazio"):
        amostras_do_manifesto(_dataset(tmp_path, []), "dev")


def test_dataset_sem_amostra_no_split(tmp_path):
    m = _dataset(tmp_path, [AMOSTRA], AMOSTRA["recortes"] + [AMOSTRA["rotulo"]])
    with pytest.raises(SystemExit, match="Nenhuma amostra utilizável.*split teste"):
        amostras_do_manifesto(m, "teste")


def test_dataset_incompleto_lista_o_que_falta(tmp_path):
    m = _dataset(tmp_path, [AMOSTRA], AMOSTRA["recortes"])  # sem o rótulo
    with pytest.raises(SystemExit, match="(?s)incompleto.*rotulos/P01_Q1.tex"):
        amostras_do_manifesto(m, "dev")


def test_dataset_completo(tmp_path):
    m = _dataset(tmp_path, [AMOSTRA], AMOSTRA["recortes"] + [AMOSTRA["rotulo"]])
    assert [a["amostra_id"] for a in amostras_do_manifesto(m, "dev")] == ["P01_Q1"]
