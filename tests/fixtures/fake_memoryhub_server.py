"""A fake MemoryHub MCP server for tests — no network, no real store.

It mirrors the *contract* of ``memoryhub.mcp_server`` (tool names, argument shapes,
and return shapes) closely enough to exercise the MCP client, the runner, and the
curator honestly, without depending on the memoryhub package being installed. The
live acceptance run in the P3 spec is what validates against the real server.

Served over stdio like the real thing. The content repo is the process cwd (the
client spawns it with ``cwd`` set to the store); memories are the ``memory/**/*.md``
files under it, with a deliberately regular frontmatter subset (scalars and
``[a, b]`` lists) parsed by :func:`_parse_frontmatter`.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import Field

STORE = Path.cwd()
CONTENT_ROOT = STORE / "memory"
_PREVIEW_CHARS = 240

# Extra fields the personal profile allows per type — enough for list_types() to be realistic.
_TYPE_FIELDS: dict[str, list[str]] = {
    "bio": [],
    "skill": ["proficiency", "source"],
    "experience": ["org", "role", "start", "end", "location", "stack", "highlights"],
    "education": ["institution", "degree", "field", "year"],
    "project": ["stack", "url", "role"],
    "goal": ["horizon", "target_date", "metric", "blocking_skills"],
    "preference": [],
    "writing": [],
}

server = FastMCP(name="fake-memoryhub")


def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---"):
        return {}, text
    _, _, rest = text.partition("---\n")
    front, _, body = rest.partition("\n---")
    meta: dict[str, Any] = {}
    for line in front.splitlines():
        if not line.strip() or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if value.startswith("[") and value.endswith("]"):
            inner = value[1:-1].strip()
            meta[key] = [item.strip() for item in inner.split(",") if item.strip()] if inner else []
        else:
            meta[key] = value
    return meta, body.lstrip("\n-").lstrip("\n")


def _docs() -> list[dict[str, Any]]:
    docs = []
    for path in sorted(CONTENT_ROOT.rglob("*.md")):
        meta, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
        if not meta.get("id"):
            continue
        meta.setdefault("tags", [])
        docs.append({"meta": meta, "body": body.strip(), "path": str(path)})
    return docs


def _summary(doc: dict[str, Any]) -> dict[str, Any]:
    return dict(doc["meta"])


def _preview(body: str) -> str:
    text = " ".join(body.split())
    return text if len(text) <= _PREVIEW_CHARS else text[: _PREVIEW_CHARS - 1] + "…"


def _tokens(*parts: Any) -> set[str]:
    blob = " ".join(
        " ".join(part) if isinstance(part, list) else str(part) for part in parts
    ).lower()
    return {tok for tok in re.split(r"[^a-z0-9]+", blob) if len(tok) >= 2}


def _matches(meta: dict[str, Any], type_, tags, status, visibility) -> bool:
    if type_ is not None and meta.get("type") != type_:
        return False
    if status is not None and meta.get("status") != status:
        return False
    if visibility is not None and meta.get("visibility") != visibility:
        return False
    if tags and not set(tags) <= set(meta.get("tags", [])):
        return False
    return True


@server.tool()
def list_memories(
    type: str | None = None,
    tags: list[str] | None = None,
    status: str | None = None,
    visibility: str | None = None,
) -> list[dict[str, Any]]:
    """Frontmatter summaries (no body), filtered by frontmatter dimensions."""
    return [
        _summary(doc)
        for doc in _docs()
        if _matches(doc["meta"], type, tags, status, visibility)
    ]


@server.tool()
def search_memory(
    query: str,
    type: str | None = None,
    tags: list[str] | None = None,
    status: str | None = None,
    limit: Annotated[int, Field(ge=1)] = 10,
) -> list[dict[str, Any]]:
    """Keyword-overlap stand-in for hybrid search: rank by shared tokens over title/desc/tags."""
    q = _tokens(query)
    scored = []
    for doc in _docs():
        meta = doc["meta"]
        if not _matches(meta, type, tags, status, None):
            continue
        score = len(q & _tokens(meta.get("title"), meta.get("description"), meta.get("tags", [])))
        if score:
            scored.append((score, meta["id"], doc))
    scored.sort(key=lambda item: (-item[0], item[1]))
    results = []
    for _, _, doc in scored[:limit]:
        item = _summary(doc)
        item["body_preview"] = _preview(doc["body"])
        results.append(item)
    return results


@server.tool()
def get_memory(id: str) -> dict[str, Any]:
    """Full frontmatter plus the complete markdown body for one memory."""
    for doc in _docs():
        if doc["meta"]["id"] == id:
            item = _summary(doc)
            item["body"] = doc["body"]
            item["path"] = doc["path"]
            return item
    raise ToolError(f"no memory with id {id!r}")


@server.tool()
def list_types() -> dict[str, list[str]]:
    """Closed type vocabulary mapped to each type's allowed extra fields."""
    return _TYPE_FIELDS


@server.tool()
def list_tags() -> dict[str, int]:
    """Tags in use with counts, most-used first."""
    counts: dict[str, int] = {}
    for doc in _docs():
        for tag in doc["meta"].get("tags", []):
            counts[tag] = counts.get(tag, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _slug(title: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "memory"
    slug, n = base, 1
    while slug in taken:
        n += 1
        slug = f"{base}-{n}"
    return slug


@server.tool()
def add_memory(
    type: str,
    title: str,
    description: str,
    body: str,
    tags: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a memory as a draft (status/source/visibility forced), returning the summary."""
    taken = {doc["meta"]["id"] for doc in _docs()}
    mem_id = _slug(title, taken)
    related = list((extra or {}).get("related", []))
    meta = {
        "id": mem_id,
        "title": title,
        "type": type,
        "description": description,
        "tags": list(tags or []),
        "status": "draft",
        "visibility": "private",
        "created": "2026-01-01",
        "updated": "2026-01-01",
        "source": "agent",
    }
    if related:
        meta["related"] = related
    front = "".join(
        f"{key}: [{', '.join(value)}]\n" if isinstance(value, list) else f"{key}: {value}\n"
        for key, value in meta.items()
    )
    out = CONTENT_ROOT / type
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{mem_id}.md").write_text(f"---\n{front}---\n\n{body}\n", encoding="utf-8")
    return meta


@server.tool()
def update_memory(
    id: str, fields: dict[str, Any] | None = None, body: str | None = None
) -> dict[str, Any]:
    """Present so the allowlist genuinely gates a server-available write. Never hit in a
    correct curator run — the curator's allowlist excludes it."""
    raise ToolError("update_memory should never be called by the curator")


@server.tool()
def archive_memory(id: str) -> dict[str, Any]:
    """Present for the same reason as update_memory; excluded from the curator allowlist."""
    raise ToolError("archive_memory should never be called by the curator")


@server.tool()
def slow(seconds: float = 5.0) -> str:
    """Block the server for ``seconds`` — stands in for a stuck/slow server so the client's
    call timeout can be exercised. Sync, so it blocks FastMCP's event loop like a real
    long-running native call would."""
    time.sleep(seconds)
    return "done"


if __name__ == "__main__":
    server.run(transport="stdio")
