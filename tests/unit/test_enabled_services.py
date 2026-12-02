"""Testes de `get_enabled_service_names` (perfis local, local_audio e ENABLED_SERVICES)."""

import logging

import pytest

from app.utils.config import (
    LAMBDA_API_ENABLED_SERVICES,
    LAMBDA_WORKER_ENABLED_SERVICES,
    LOCAL_AUDIO_ENABLED_SERVICES,
    LOCAL_ENABLED_SERVICES,
    get_app_runtime,
    get_enabled_service_names,
    get_max_upload_size_bytes,
    get_uploads_dir,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("APP_RUNTIME", raising=False)
    monkeypatch.delenv("ENABLED_SERVICES", raising=False)


def test_default_sem_app_runtime_usa_local_audio():
    assert get_app_runtime() == "local_audio"
    assert get_enabled_service_names() == LOCAL_AUDIO_ENABLED_SERVICES


def test_app_runtime_invalido_cai_em_local_audio(monkeypatch):
    monkeypatch.setenv("APP_RUNTIME", "foo")
    assert get_app_runtime() == "local_audio"


def test_app_runtime_local_carrega_todos_os_servicos(monkeypatch):
    monkeypatch.setenv("APP_RUNTIME", "local")
    assert get_enabled_service_names() == LOCAL_ENABLED_SERVICES


def test_uploads_dir_local_audio_usa_tmp(monkeypatch):
    monkeypatch.delenv("UPLOADS_DIR", raising=False)
    monkeypatch.setenv("APP_RUNTIME", "local_audio")
    assert get_uploads_dir() == "/tmp/uploads"


def test_uploads_dir_local_usa_pasta_relativa(monkeypatch):
    monkeypatch.delenv("UPLOADS_DIR", raising=False)
    monkeypatch.setenv("APP_RUNTIME", "local")
    assert get_uploads_dir() == "uploads"


def test_max_upload_local_audio_padrao_25mb(monkeypatch):
    monkeypatch.delenv("MAX_UPLOAD_SIZE_MB", raising=False)
    monkeypatch.setenv("APP_RUNTIME", "local_audio")
    assert get_max_upload_size_bytes() == 25 * 1024 * 1024


def test_max_upload_local_audio_respeita_env(monkeypatch):
    monkeypatch.setenv("APP_RUNTIME", "local_audio")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "10")
    assert get_max_upload_size_bytes() == 10 * 1024 * 1024


def test_local_audio_carrega_apenas_transcricao(monkeypatch):
    monkeypatch.setenv("APP_RUNTIME", "local_audio")
    assert get_app_runtime() == "local_audio"
    assert get_enabled_service_names() == LOCAL_AUDIO_ENABLED_SERVICES == ("transcription",)


def test_local_com_enabled_services_restringe(monkeypatch):
    monkeypatch.setenv("APP_RUNTIME", "local")
    monkeypatch.setenv("ENABLED_SERVICES", "transcription")
    assert get_enabled_service_names() == ("transcription",)


def test_enabled_services_ignora_nome_invalido_e_mantem_validos(monkeypatch, caplog):
    monkeypatch.setenv("APP_RUNTIME", "local")
    monkeypatch.setenv("ENABLED_SERVICES", "text, foo ,transcription,transcription")
    with caplog.at_level(logging.WARNING, logger="app.utils.config"):
        result = get_enabled_service_names()
    # Ordem estável (a da lista de serviços conhecidos) e sem duplicatas.
    assert result == ("transcription", "text")
    assert "foo" in caplog.text


def test_enabled_services_so_invalidos_usa_padrao_do_perfil(monkeypatch):
    monkeypatch.setenv("APP_RUNTIME", "local_audio")
    monkeypatch.setenv("ENABLED_SERVICES", "foo,bar")
    assert get_enabled_service_names() == LOCAL_AUDIO_ENABLED_SERVICES


@pytest.mark.parametrize(
    "runtime, expected",
    [
        ("lambda", LAMBDA_WORKER_ENABLED_SERVICES),
        ("lambda_worker", LAMBDA_WORKER_ENABLED_SERVICES),
        ("lambda_api", LAMBDA_API_ENABLED_SERVICES),
    ],
)
def test_lambda_ignora_enabled_services(monkeypatch, runtime, expected):
    monkeypatch.setenv("APP_RUNTIME", runtime)
    monkeypatch.setenv("ENABLED_SERVICES", "transcription")
    assert get_enabled_service_names() == expected
