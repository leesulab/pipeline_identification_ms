"""Point d'entrée du sidecar autonome construit avec PyInstaller."""

import os
import sys

# Garantir UTF-8 avant le chargement du backend.
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def configure_standard_streams():
    """Configurer les sorties Python lorsqu'elles sont disponibles."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)

        if stream is None:
            continue

        if hasattr(stream, "reconfigure"):
            stream.reconfigure(
                encoding="utf-8",
                errors="backslashreplace",
            )


configure_standard_streams()

from api import app as api_app  # noqa: E402, F401
from api.sidecar import main  # noqa: E402


if __name__ == "__main__":
    main()
