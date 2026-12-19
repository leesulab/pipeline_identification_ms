"""Capture des sorties console par job, compatible avec FastAPI."""

import sys
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Iterator, Optional, TextIO


_active_log: ContextVar[Optional[Path]] = ContextVar(
    "active_job_console_log",
    default=None,
)

_lock = threading.RLock()
_installed = False


class JobConsoleStream:
    """Duplique stdout vers le journal du job actif."""

    def __init__(self, original: TextIO):
        self.original = original

    def write(self, text: str) -> int:
        with _lock:
            self.original.write(text)

            path = _active_log.get()

            if path is not None and text:
                with path.open("a", encoding="utf-8") as stream:
                    stream.write(text)

        return len(text)

    def flush(self) -> None:
        with _lock:
            self.original.flush()

    def __getattr__(self, name: str):
        return getattr(self.original, name)


def install_job_console() -> None:
    """Installe une seule fois l'adaptateur stdout."""
    global _installed

    with _lock:
        if not _installed:
            sys.stdout = JobConsoleStream(sys.stdout)
            _installed = True


@contextmanager
def capture_job_console(
    log_file: Path,
) -> Iterator[None]:
    """Associe les sorties du thread courant à un job."""

    install_job_console()

    log_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    token = _active_log.set(log_file)

    try:
        yield
    finally:
        _active_log.reset(token)
