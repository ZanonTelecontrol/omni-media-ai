"""Limpeza periódica de arquivos temporários em UPLOADS_DIR."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from app.utils.config import (
    get_uploads_cleanup_interval_seconds,
    get_uploads_cleanup_max_age_seconds,
    get_uploads_dir,
)

logger = logging.getLogger(__name__)


def cleanup_stale_uploads(
    uploads_dir: str | Path | None = None,
    *,
    max_age_seconds: int | None = None,
    now: float | None = None,
) -> int:
    """
    Remove arquivos regulares em `uploads_dir` com mtime mais antigo que max_age.

    Não desce em subpastas. Ignora erros por arquivo e continua.
    Retorna a quantidade removida.
    """
    directory = Path(uploads_dir if uploads_dir is not None else get_uploads_dir())
    age = (
        max_age_seconds
        if max_age_seconds is not None
        else get_uploads_cleanup_max_age_seconds()
    )
    if age < 1:
        return 0
    if not directory.is_dir():
        return 0

    cutoff = (now if now is not None else time.time()) - age
    removed = 0
    for entry in directory.iterdir():
        try:
            if not entry.is_file():
                continue
            if entry.stat().st_mtime >= cutoff:
                continue
            entry.unlink(missing_ok=True)
            removed += 1
        except OSError as exc:
            logger.warning("Falha ao remover upload antigo %s: %s", entry, exc)
    if removed:
        logger.info(
            "Limpeza de uploads: %d arquivo(s) removido(s) em %s (idade > %ds).",
            removed,
            directory,
            age,
        )
    return removed


async def uploads_cleanup_loop(stop_event: asyncio.Event) -> None:
    """Varre uploads no startup e depois a cada intervalo até `stop_event`."""
    interval = get_uploads_cleanup_interval_seconds()
    # Sempre uma passagem no boot (órfãos de crash anterior).
    await asyncio.to_thread(cleanup_stale_uploads)
    if interval <= 0:
        logger.info("Limpeza periódica de uploads desligada (intervalo=0).")
        return

    logger.info(
        "Limpeza periódica de uploads a cada %ds (max_age=%ds).",
        interval,
        get_uploads_cleanup_max_age_seconds(),
    )
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
            break
        except asyncio.TimeoutError:
            await asyncio.to_thread(cleanup_stale_uploads)
