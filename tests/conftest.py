from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

import keyring
import pytest
from keyring.backend import KeyringBackend
from keyring.errors import PasswordDeleteError

FIXTURES = Path(__file__).parent / "fixtures"
FAKE_SERVER = FIXTURES / "fake_memoryhub_server.py"
CURATION_STORE = FIXTURES / "curation_store"


class InMemoryKeyring(KeyringBackend):
    priority = 1

    def __init__(self) -> None:
        super().__init__()
        self._store: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self._store.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self._store[(service, username)] = password

    def delete_password(self, service: str, username: str) -> None:
        if (service, username) not in self._store:
            raise PasswordDeleteError(username)
        del self._store[(service, username)]


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect all AgentKeel state (telemetry DB, model cache) to a tmp dir, and
    make sure no real key leaks in from the host environment."""
    home = tmp_path / "keelhome"
    monkeypatch.setenv("AGENTKEEL_HOME", str(home))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    return home


@pytest.fixture(autouse=True)
def isolated_keyring() -> KeyringBackend:
    """Never touch the host OS keyring — tests must not read real keys (or make
    network calls with them) and must not write junk into the user's vault."""
    previous = keyring.get_keyring()
    backend = InMemoryKeyring()
    keyring.set_keyring(backend)
    yield backend
    keyring.set_keyring(previous)


def read_calls(home: Path) -> list[dict[str, Any]]:
    """All telemetry rows from the default DB under an isolated home."""
    with sqlite3.connect(home / "telemetry.db") as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM calls ORDER BY id").fetchall()
    return [dict(row) for row in rows]


def fake_server_args() -> list[str]:
    """Args to spawn the fake MemoryHub MCP server with the current interpreter."""
    return [str(FAKE_SERVER)]


@pytest.fixture
def curation_store(tmp_path: Path) -> Path:
    """A writable copy of the golden fixture store — so add_memory drafts don't dirty the repo."""
    dest = tmp_path / "store"
    shutil.copytree(CURATION_STORE, dest)
    return dest


@pytest.fixture
def python_exe() -> str:
    """The interpreter used to spawn the fake stdio server (has the mcp package in-venv)."""
    return sys.executable
