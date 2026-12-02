"""Testes da limpeza de arquivos em UPLOADS_DIR."""

import time
from pathlib import Path

from app.utils.uploads_cleanup import cleanup_stale_uploads


def test_cleanup_remove_apenas_arquivos_antigos(tmp_path: Path):
    old_file = tmp_path / "old.ogg"
    new_file = tmp_path / "new.ogg"
    old_file.write_bytes(b"old")
    new_file.write_bytes(b"new")
    past = time.time() - 120
    # mtime antigo só no arquivo "old"
    import os

    os.utime(old_file, (past, past))

    removed = cleanup_stale_uploads(tmp_path, max_age_seconds=60)
    assert removed == 1
    assert not old_file.exists()
    assert new_file.exists()


def test_cleanup_ignora_subpastas(tmp_path: Path):
    nested = tmp_path / "subdir"
    nested.mkdir()
    nested_file = nested / "inside.bin"
    nested_file.write_bytes(b"x")
    past = time.time() - 9999
    import os

    os.utime(nested_file, (past, past))

    removed = cleanup_stale_uploads(tmp_path, max_age_seconds=60)
    assert removed == 0
    assert nested_file.exists()


def test_cleanup_diretorio_ausente_retorna_zero(tmp_path: Path):
    missing = tmp_path / "nao-existe"
    assert cleanup_stale_uploads(missing, max_age_seconds=60) == 0
