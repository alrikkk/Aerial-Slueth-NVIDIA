# Copyright 2026 alrikkk
# SPDX-License-Identifier: Apache-2.0
"""Environment-backed runtime settings for Sionna Link Lab.

All knobs can be overridden via environment variables so deployments do not
rely on hardcoded paths, origins, or secrets.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path

def load_dotenv_file(env_path: Path | None = None) -> None:
    """Populate ``os.environ`` from a local ``.env`` file without overwriting existing vars."""
    candidates = (
        [env_path]
        if env_path is not None
        else [
            Path.cwd() / ".env",
            Path(__file__).resolve().parents[2] / ".env",
        ]
    )
    for path in candidates:
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)
        break


load_dotenv_file()

DEFAULT_DB_PATH = Path(os.environ.get("LINK_LAB_DB_PATH", "data/link_lab.db"))
DEFAULT_CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get(
        "LINK_LAB_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

# Optional SHA-256 hex digest of the API key required on /api/* endpoints.
# Only the one-way hash is stored/compared on the backend (never plaintext).
API_KEY_HASH_ENV = "LINK_LAB_API_KEY_HASH"


def sha256_hex(value: str) -> str:
    """Return lowercase SHA-256 hex digest for a string."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def verify_api_key(provided_key: str | None, expected_hash: str | None) -> bool:
    """Constant-time check of a plaintext API key against a SHA-256 hex digest.

    If ``expected_hash`` is unset/empty, authentication is disabled (local dev).
    """
    if not expected_hash:
        return True
    if not provided_key:
        return False
    return hmac.compare_digest(sha256_hex(provided_key), expected_hash.strip().lower())
