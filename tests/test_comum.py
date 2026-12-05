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
