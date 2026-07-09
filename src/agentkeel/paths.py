"""Filesystem locations for AgentKeel's on-disk state.

Everything (telemetry DB, model-catalog cache) lives under one directory so
tests and embedding apps can redirect it with a single environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path

HOME_ENV_VAR = "AGENTKEEL_HOME"


def agentkeel_home() -> Path:
    """`$AGENTKEEL_HOME` if set, else `~/.agentkeel`. Created on demand by callers."""
    override = os.environ.get(HOME_ENV_VAR)
    if override:
        return Path(override)
    return Path.home() / ".agentkeel"


def runs_dir() -> Path:
    """Where agent run transcripts (`<run_id>.jsonl`) are written."""
    return agentkeel_home() / "runs"


def reports_dir() -> Path:
    """Where agent-authored reports (e.g. curation-<date>.md) are written."""
    return agentkeel_home() / "reports"
