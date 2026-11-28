"""Atomic file writes that tolerate brief Windows sync/antivirus locks."""

import os
from pathlib import Path
import tempfile
import time


def replace_file(temporary: Path, destination: Path) -> None:
    """Retry only transient permission failures; preserve the prior complete file."""
    for attempt in range(7):
        try:
            temporary.replace(destination)
            return
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(0.05 * 2**attempt)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
