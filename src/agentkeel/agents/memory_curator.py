"""The Memory Curator — the roadmap's deliberately *safe* first platform agent.

It reads the personal-memory store over MCP and proposes clean-ups, but it can never
edit an active memory: its only write is ``add_memory``, which the server forces to a
private draft, and the runner's allowlist keeps ``update_memory``/``archive_memory`` out
of reach in code. Everything it finds becomes either a **draft** (duplicate-merge
proposals) or a **report entry** (link and tag suggestions) for a human to apply via
``/memory-review``. Wrong output therefore costs nothing.

Three bounded passes, each a structured-output sub-task on a cheap-tier model:

* **dupes** — candidate pairs come from mutual retrieval (each memory's title +
  description + tags as the query; a pair is a candidate only when each retrieves the
  other), then one :class:`DuplicateVerdict` per pair. Confirmed duplicates get a draft
  merge proposal whose body carries a ``Supersedes:`` line; the human archives the
  originals on approval — the agent never does.
* **links** — from co-retrieval + shared tags, propose ``related`` links the store is
  missing. Report only (an ``update_memory`` to an active memory would be an unreviewed
  live edit).
* **tags** — cluster the tag vocabulary into near-synonyms and propose canonical spellings.
  Report only.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from agentkeel.paths import reports_dir
from agentkeel.runner import AgentRun
from agentkeel.types import Message

if TYPE_CHECKING:
    from agentkeel.client import Client
    from agentkeel.mcp_client import MCPToolset

logger = logging.getLogger(__name__)

AGENT_NAME = "memory-curator"

#: The hard safety rail (enforced in :class:`~agentkeel.runner.AgentRun`): read tools plus
#: ``add_memory`` only. No ``update_memory``, no ``archive_memory`` — a prompt failure cannot
#: touch an active memory even though the server would permit an update.
CURATOR_TOOLS: frozenset[str] = frozenset(
    {
        "list_memories",
        "search_memory",
        "get_memory",
        "list_tags",
        "list_types",
        "recall_bundle",
        "context_stats",
        "add_memory",
    }
)

PASS_NAMES: tuple[str, ...] = ("dupes", "links", "tags")


# -- structured verdict models (the schemas the cheap-tier model must fill) -----------------


class DuplicateVerdict(BaseModel):
    """Verdict on one candidate pair. For anything but ``duplicate`` the merged_* fields are
    left empty (the schema keeps them required so strict JSON mode stays happy)."""

    relation: Literal["duplicate", "overlapping", "distinct"]
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    merged_title: str
    merged_description: str
    merged_body: str


class LinkProposal(BaseModel):
    target_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class LinkVerdicts(BaseModel):
    proposals: list[LinkProposal]


class TagCluster(BaseModel):
    canonical: str
    variants: list[str]
    rationale: str


class TagDrift(BaseModel):
    clusters: list[TagCluster]


# -- findings + result -----------------------------------------------------------------------


@dataclass
class DuplicateFinding:
    pair: tuple[str, str]
    relation: str
    confidence: float
    rationale: str
    draft_id: str | None = None  # set when a merge-proposal draft was created


@dataclass
class LinkFinding:
    source: str
    target: str
    confidence: float
    rationale: str
    shared_tags: list[str]


@dataclass
class TagFinding:
    canonical: str
    variants: list[str]
    rationale: str


@dataclass
class CurationResult:
    run_id: str
    store: str
    dry_run: bool
    passes: list[str]
    duplicates: list[DuplicateFinding] = field(default_factory=list)
    links: list[LinkFinding] = field(default_factory=list)
    tags: list[TagFinding] = field(default_factory=list)
    drafts_created: list[str] = field(default_factory=list)
    candidate_pairs: int = 0
    report_path: Path | None = None

    @property
    def counts(self) -> dict[str, int]:
        return {
            "candidate_pairs": self.candidate_pairs,
            "duplicates": sum(1 for d in self.duplicates if d.relation == "duplicate"),
            "overlapping": sum(1 for d in self.duplicates if d.relation == "overlapping"),
            "link_suggestions": len(self.links),
            "tag_clusters": len(self.tags),
            "drafts_created": len(self.drafts_created),
        }


class CuratorError(RuntimeError):
    """A read the curator depends on failed (e.g. the store returned a non-JSON error)."""


class MemoryCurator:
    def __init__(
        self,
        client: Client,
        toolset: MCPToolset,
        *,
        model: str,
        store: str | Path = "",
        dry_run: bool = False,
        dup_confidence: float = 0.7,
        link_confidence: float = 0.6,
        search_limit: int = 5,
        max_pairs: int = 200,
        max_link_candidates: int = 8,
        temperature: float = 0.0,
        report_dir: str | Path | None = None,
        transcript_dir: str | Path | None = None,
    ) -> None:
        self.client = client
        self.toolset = toolset
        self.model = model
        self.store = str(store)
        self.dry_run = dry_run
        self.dup_confidence = dup_confidence
        self.link_confidence = link_confidence
        self.search_limit = search_limit
        self.max_pairs = max_pairs
        self.max_link_candidates = max_link_candidates
        self.temperature = temperature
        self._report_dir = Path(report_dir) if report_dir is not None else reports_dir()
        self._transcript_dir = transcript_dir
        self._bodies: dict[str, dict[str, Any]] = {}

    # -- entry point -------------------------------------------------------------

    def curate(self, passes: set[str] | None = None) -> CurationResult:
        """Run the requested passes (default: all) under one telemetry run, write the report."""
        selected = set(passes) if passes else set(PASS_NAMES)
        result = CurationResult(
            run_id="",
            store=self.store,
            dry_run=self.dry_run,
            passes=[name for name in PASS_NAMES if name in selected],
        )
        with AgentRun(
            agent=AGENT_NAME,
            client=self.client,
            toolset=self.toolset,
            model=self.model,
            allowed_tools=set(CURATOR_TOOLS),
            transcript_dir=self._transcript_dir,
        ) as run:
            result.run_id = run.run_id
            memories = self._load_active(run)
            retrieved: dict[str, set[str]] = {}
            if selected & {"dupes", "links"}:
                pairs, retrieved = self._candidate_pairs(run, memories)
                result.candidate_pairs = len(pairs)
            if "dupes" in selected:
                with run.task("dupes"):
                    result.duplicates = self._dupes(run, memories, pairs)
            if "links" in selected:
                with run.task("links"):
                    result.links = self._links(run, memories, retrieved)
            if "tags" in selected:
                with run.task("tags"):
                    result.tags = self._tags(run)
            result.drafts_created = [d.draft_id for d in result.duplicates if d.draft_id]
            run.note("summary", counts=result.counts, drafts=result.drafts_created)
            result.report_path = self._write_report(result)
        return result

    # -- reads -------------------------------------------------------------------

    def _read(self, run: AgentRun, name: str, **arguments: Any) -> Any:
        text = run.call_tool(name, arguments)
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise CuratorError(f"read {name}({arguments}) returned non-JSON: {text[:200]}") from exc

    def _load_active(self, run: AgentRun) -> dict[str, dict[str, Any]]:
        rows = self._read(run, "list_memories", status="active")
        return {row["id"]: row for row in rows if row.get("id")}

    def _get(self, run: AgentRun, memory_id: str) -> dict[str, Any]:
        if memory_id not in self._bodies:
            self._bodies[memory_id] = self._read(run, "get_memory", id=memory_id)
        return self._bodies[memory_id]

    @staticmethod
    def _query(memory: dict[str, Any]) -> str:
        # title + description + tags: title/description are the semantic core; tags stand in for
        # topical similarity so co-retrieval works even under a weak (keyword) search backend.
        tags = " ".join(memory.get("tags", []) or [])
        return f"{memory.get('title', '')}. {memory.get('description', '')}. {tags}".strip()

    def _candidate_pairs(
        self, run: AgentRun, memories: dict[str, dict[str, Any]]
    ) -> tuple[list[tuple[str, str]], dict[str, set[str]]]:
        """Mutual-retrieval candidate pairs, plus each memory's retrieval set (reused by links)."""
        retrieved: dict[str, set[str]] = {}
        for memory_id, memory in memories.items():
            hits = self._read(
                run,
                "search_memory",
                query=self._query(memory),
                status="active",
                limit=self.search_limit,
            )
            retrieved[memory_id] = {
                hit["id"]
                for hit in hits
                if hit.get("id") and hit["id"] != memory_id and hit["id"] in memories
            }
        pairs: set[tuple[str, str]] = set()
        for source, hits in retrieved.items():
            for other in hits:
                if source in retrieved.get(other, set()):
                    pairs.add(tuple(sorted((source, other))))  # type: ignore[arg-type]
        ordered = sorted(pairs)
        if len(ordered) > self.max_pairs:
            logger.warning(
                "curator: %d candidate pairs exceeds max_pairs=%d; truncating",
                len(ordered),
                self.max_pairs,
            )
            ordered = ordered[: self.max_pairs]
        return ordered, retrieved

    # -- pass a: near-duplicates -------------------------------------------------

    def _dupes(
        self,
        run: AgentRun,
        memories: dict[str, dict[str, Any]],
        pairs: list[tuple[str, str]],
    ) -> list[DuplicateFinding]:
        findings: list[DuplicateFinding] = []
        for left_id, right_id in pairs:
            left, right = self._get(run, left_id), self._get(run, right_id)
            verdict = self.client.complete_structured(
                _dup_messages(left, right),
                model=self.model,
                output_type=DuplicateVerdict,
                temperature=self.temperature,
                # Room for a full merged_body plus any reasoning tokens a cheap model spends
                # before the JSON — too small and the object truncates mid-string (invalid JSON).
                max_tokens=4096,
            )
            run.note(
                "dup_verdict",
                pair=[left_id, right_id],
                relation=verdict.relation,
                confidence=verdict.confidence,
                rationale=verdict.rationale,
            )
            draft_id: str | None = None
            if verdict.relation == "duplicate" and verdict.confidence >= self.dup_confidence:
                draft_id = self._create_merge_draft(run, left, right, verdict)
            findings.append(
                DuplicateFinding(
                    pair=(left_id, right_id),
                    relation=verdict.relation,
                    confidence=verdict.confidence,
                    rationale=verdict.rationale,
                    draft_id=draft_id,
                )
            )
        return findings

    def _create_merge_draft(
        self,
        run: AgentRun,
        left: dict[str, Any],
        right: dict[str, Any],
        verdict: DuplicateVerdict,
    ) -> str | None:
        if self.dry_run:
            return None
        merged_body = verdict.merged_body.strip() or _fallback_merge_body(left, right)
        # The Supersedes line is the human's cue to archive the originals on approval; the agent
        # never archives. No `related` link back to the originals — they're about to be trashed.
        body = f"{merged_body}\n\nSupersedes: {left['id']}, {right['id']}"
        tags = sorted(set(left.get("tags", []) or []) | set(right.get("tags", []) or []))
        summary = self._read(
            run,
            "add_memory",
            type=left.get("type", "skill"),
            title=verdict.merged_title.strip() or left.get("title", ""),
            description=verdict.merged_description.strip() or left.get("description", ""),
            body=body,
            tags=tags,
        )
        draft_id = summary.get("id")
        run.note("draft_created", draft_id=draft_id, supersedes=[left["id"], right["id"]])
        return draft_id

    # -- pass b: missing related links -------------------------------------------

    def _links(
        self,
        run: AgentRun,
        memories: dict[str, dict[str, Any]],
        retrieved: dict[str, set[str]],
    ) -> list[LinkFinding]:
        seen: dict[tuple[str, str], LinkFinding] = {}
        for memory_id, memory in memories.items():
            existing = set(memory.get("related", []) or [])
            candidates = self._link_candidates(memory_id, memory, memories, retrieved, existing)
            if not candidates:
                continue
            verdicts = self.client.complete_structured(
                _link_messages(memory, [memories[c] for c in candidates]),
                model=self.model,
                output_type=LinkVerdicts,
                temperature=self.temperature,
                max_tokens=2048,
            )
            for proposal in verdicts.proposals:
                target = proposal.target_id
                if (
                    target not in memories
                    or target == memory_id
                    or target in existing
                    or proposal.confidence < self.link_confidence
                ):
                    continue
                key = (min(memory_id, target), max(memory_id, target))
                shared = sorted(
                    set(memory.get("tags", []) or []) & set(memories[target].get("tags", []) or [])
                )
                finding = LinkFinding(
                    source=memory_id,
                    target=target,
                    confidence=proposal.confidence,
                    rationale=proposal.rationale,
                    shared_tags=shared,
                )
                # A↔B may be proposed from both ends; keep the more confident direction once.
                if key not in seen or finding.confidence > seen[key].confidence:
                    seen[key] = finding
            run.note(
                "link_verdicts",
                source=memory_id,
                proposed=[p.target_id for p in verdicts.proposals],
            )
        return sorted(seen.values(), key=lambda f: (-f.confidence, f.source, f.target))

    def _link_candidates(
        self,
        memory_id: str,
        memory: dict[str, Any],
        memories: dict[str, dict[str, Any]],
        retrieved: dict[str, set[str]],
        existing: set[str],
    ) -> list[str]:
        my_tags = set(memory.get("tags", []) or [])
        candidates = set(retrieved.get(memory_id, set()))
        for other_id, other in memories.items():
            if other_id != memory_id and len(my_tags & set(other.get("tags", []) or [])) >= 2:
                candidates.add(other_id)
        candidates -= existing
        candidates.discard(memory_id)
        return sorted(candidates)[: self.max_link_candidates]

    # -- pass c: tag drift -------------------------------------------------------

    def _tags(self, run: AgentRun) -> list[TagFinding]:
        counts = self._read(run, "list_tags")
        if not counts:
            return []
        drift = self.client.complete_structured(
            _tag_messages(counts),
            model=self.model,
            output_type=TagDrift,
            temperature=self.temperature,
            max_tokens=2048,
        )
        findings: list[TagFinding] = []
        for cluster in drift.clusters:
            variants = [v for v in cluster.variants if v in counts and v != cluster.canonical]
            if variants:
                findings.append(
                    TagFinding(
                        canonical=cluster.canonical,
                        variants=variants,
                        rationale=cluster.rationale,
                    )
                )
        return findings

    # -- report ------------------------------------------------------------------

    def _write_report(self, result: CurationResult) -> Path:
        self._report_dir.mkdir(parents=True, exist_ok=True)
        path = self._report_dir / f"curation-{date.today().isoformat()}.md"
        if path.exists():  # keep multiple same-day runs distinct
            path = self._report_dir / f"curation-{date.today().isoformat()}-{result.run_id[:8]}.md"
        path.write_text(render_report(result), encoding="utf-8")
        logger.info("wrote curation report: %s", path)
        return path


# -- scoring (fixture P/R baseline; P4 turns this into a scored suite) -----------------------


def dedupe_precision_recall(
    duplicates: list[DuplicateFinding], labels: dict[str, Any]
) -> dict[str, float | int]:
    """Precision/recall of confirmed duplicates against a labels file's gold ``duplicate`` pairs.

    'overlapping' gold pairs are true negatives for dedupe — predicting one as a duplicate is a
    false positive.
    """
    predicted = {
        tuple(sorted(f.pair)) for f in duplicates if f.relation == "duplicate"
    }
    gold = {
        tuple(sorted(entry["pair"]))
        for entry in labels.get("duplicates", [])
        if entry.get("relation") == "duplicate"
    }
    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    return {"precision": precision, "recall": recall, "tp": tp, "fp": fp, "fn": fn}


# -- prompt builders + rendering -------------------------------------------------------------


def _memory_block(memory: dict[str, Any]) -> str:
    return (
        f"id: {memory.get('id')}\n"
        f"type: {memory.get('type')}\n"
        f"title: {memory.get('title')}\n"
        f"description: {memory.get('description')}\n"
        f"tags: {', '.join(memory.get('tags', []) or [])}\n"
        f"body: {memory.get('body', '').strip()}"
    )


_DUP_SYSTEM = (
    "You are a careful memory-store curator. You judge whether two memory entries are the same "
    "underlying fact and should be merged. Be conservative: only 'duplicate' when they clearly "
    "cover the same thing and keeping both is redundant. Use 'overlapping' when they are related "
    "but each carries distinct content worth keeping separately, and 'distinct' otherwise. "
    "When (and only when) the relation is 'duplicate', propose a merged_title, merged_description, "
    "and merged_body that preserve every substantive detail from both; otherwise leave those three "
    "fields as empty strings. confidence is your certainty in the relation (0-1)."
)


def _dup_messages(left: dict[str, Any], right: dict[str, Any]) -> list[Message]:
    return [
        Message(role="system", content=_DUP_SYSTEM),
        Message(
            role="user",
            content=(
                "Memory A:\n"
                f"{_memory_block(left)}\n\n"
                "Memory B:\n"
                f"{_memory_block(right)}\n\n"
                "Judge the relationship between A and B."
            ),
        ),
    ]


_LINK_SYSTEM = (
    "You are a memory-store curator proposing 'related' links. Given a source memory and a list "
    "of candidate memories, return only the candidates that are genuinely related enough that a "
    "reader of the source would want to follow a link to them. Do not invent ids — only use ids "
    "from the candidate list. confidence is 0-1; omit weak associations."
)


def _link_messages(source: dict[str, Any], candidates: list[dict[str, Any]]) -> list[Message]:
    candidate_text = "\n\n".join(_memory_block(candidate) for candidate in candidates)
    return [
        Message(role="system", content=_LINK_SYSTEM),
        Message(
            role="user",
            content=(
                "Source memory:\n"
                f"{_memory_block(source)}\n\n"
                "Candidate memories:\n"
                f"{candidate_text}\n\n"
                "Which candidates warrant a 'related' link from the source?"
            ),
        ),
    ]


_TAG_SYSTEM = (
    "You are a memory-store curator canonicalizing tags. Given the tag vocabulary with usage "
    "counts, cluster near-synonyms and abbreviations that mean the same thing (e.g. 'k8s' and "
    "'kubernetes', 'ml' and 'machine-learning'). For each cluster pick the clearest canonical "
    "spelling (prefer the more-used, unabbreviated form) and list the other spellings as variants. "
    "Only include clusters with a real duplication; do not merge tags that are genuinely different."
)


def _tag_messages(counts: dict[str, int]) -> list[Message]:
    listing = "\n".join(f"- {tag} ({count})" for tag, count in counts.items())
    return [
        Message(role="system", content=_TAG_SYSTEM),
        Message(role="user", content=f"Tag vocabulary:\n{listing}\n\nCluster the near-synonyms."),
    ]


def _fallback_merge_body(left: dict[str, Any], right: dict[str, Any]) -> str:
    return f"{left.get('body', '').strip()}\n\n{right.get('body', '').strip()}".strip()


def render_report(result: CurationResult) -> str:
    lines: list[str] = []
    lines.append(f"# Memory curation report — {date.today().isoformat()}")
    lines.append("")
    lines.append(f"- Store: `{result.store}`")
    lines.append(f"- Run id: `{result.run_id}`")
    lines.append(f"- Passes: {', '.join(result.passes) or '(none)'}")
    lines.append(f"- Mode: {'dry-run (no writes)' if result.dry_run else 'live'}")
    lines.append("")
    lines.append("## Summary")
    for key, value in result.counts.items():
        lines.append(f"- {key.replace('_', ' ')}: {value}")
    lines.append("")

    if "dupes" in result.passes:
        lines.append("## Near-duplicates")
        confirmed = [d for d in result.duplicates if d.relation == "duplicate"]
        if not result.duplicates:
            lines.append("_No candidate pairs._")
        for finding in result.duplicates:
            marker = {"duplicate": "🔴", "overlapping": "🟡", "distinct": "⚪"}.get(
                finding.relation, "•"
            )
            a, b = finding.pair
            draft = f" → draft `{finding.draft_id}`" if finding.draft_id else ""
            lines.append(
                f"- {marker} **{finding.relation}** ({finding.confidence:.2f}) "
                f"`{a}` ↔ `{b}`{draft}"
            )
            lines.append(f"  - {finding.rationale}")
        if result.drafts_created:
            lines.append("")
            lines.append(
                "Merge-proposal drafts created (approve & archive originals via `/memory-review`): "
                + ", ".join(f"`{d}`" for d in result.drafts_created)
            )
        elif confirmed and result.dry_run:
            lines.append("")
            lines.append("_Dry-run: no drafts written. Re-run without `--dry-run` to create them._")
        lines.append("")

    if "links" in result.passes:
        lines.append("## Suggested `related` links (apply by hand)")
        if not result.links:
            lines.append("_None._")
        for finding in result.links:
            shared = (
                f" [shared tags: {', '.join(finding.shared_tags)}]" if finding.shared_tags else ""
            )
            lines.append(
                f"- `{finding.source}` ↔ `{finding.target}` ({finding.confidence:.2f}){shared}"
            )
            lines.append(f"  - {finding.rationale}")
        lines.append("")

    if "tags" in result.passes:
        lines.append("## Tag canonicalization (apply by hand)")
        if not result.tags:
            lines.append("_No drift detected._")
        for finding in result.tags:
            variants = ", ".join(f"`{v}`" for v in finding.variants)
            lines.append(f"- Canonical `{finding.canonical}` ← {variants}")
            lines.append(f"  - {finding.rationale}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
