"""
ace/dotenv.py — Load KEY=VALUE lines from a .env file into os.environ.

No dependency. Existing environment variables win unless override=True.
Values are never logged; the function returns only the names it set.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _parse_value(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
        return raw[1:-1]
    # unquoted: drop an inline comment that follows whitespace
    for i, ch in enumerate(raw):
        if ch == "#" and i > 0 and raw[i - 1] in " \t":
            return raw[:i].rstrip()
    return raw


def load_dotenv(path: Optional[str | Path] = None, override: bool = False) -> list[str]:
    """Load path (default: <repo>/.env). Returns the names of the variables that were set."""
    p = Path(path) if path else REPO_ROOT / ".env"
    if not p.is_file():
        return []
    loaded = []
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, raw = line.split("=", 1)
        key = key.strip()
        value = _parse_value(raw)
        if not key or not value:
            continue  # an empty placeholder such as DEEPSEEK_API_KEY= sets nothing
        if override or not os.environ.get(key):
            os.environ[key] = value
            loaded.append(key)
    return loaded
