"""Memory curator against the golden fixture store with canned LLM verdicts (no network).

Reads are real MCP calls to the fake server over the fixture store; the model's structured
verdicts are scripted with respx and routed by prompt content. Also covers the dedupe P/R
baseline and the end-to-end CLI ``run`` command.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest
import respx
from conftest import FAKE_SERVER, fake_server_args
from typer.testing import CliRunner

from agentkeel.agents.memory_curator import (
    CurationResult,
    DuplicateFinding,
    LinkFinding,
    MemoryCurator,
    TagFinding,
    dedupe_precision_recall,
    render_report,
)
from agentkeel.cli import app
from agentkeel.client import Client
from agentkeel.mcp_client import MCPToolset

BASE = "https://openrouter.ai/api/v1"

# Ground truth the canned model "knows" — must match tests/fixtures/curation_store/labels.json.
DUP_GOLD = {("skill-async-python", "skill-asyncio"), ("skill-k8s", "skill-kubernetes")}
OVERLAP = {("skill-rag-systems", "skill-vector-search")}
MISSING_LINKS = {
    frozenset(pair)
    for pair in [
        ("skill-rag-systems", "skill-vector-search"),
        ("skill-ml-fundamentals", "skill-deep-learning"),
        ("experience-rdi-senior", "skill-agentic-kb"),
    ]
}


def _verdict_response(payload: dict) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "cheap/model",
            "choices": [
                {
                    "message": {"role": "assistant", "content": json.dumps(payload)},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 60, "completion_tokens": 30, "cost": 0.0001},
        },
    )


def canned_llm(request: httpx.Request) -> httpx.Response:
    """Route a structured-output request to the right canned verdict by prompt content."""
    messages = json.loads(request.content)["messages"]
    user = messages[-1]["content"]

    if "Judge the relationship" in user:
        left = re.search(r"Memory A:\nid: (\S+)", user).group(1)
        right = re.search(r"Memory B:\nid: (\S+)", user).group(1)
        pair = tuple(sorted((left, right)))
        if pair in DUP_GOLD:
            return _verdict_response(
                {
                    "relation": "duplicate",
                    "confidence": 0.95,
                    "rationale": f"{left} and {right} describe the same thing",
                    "merged_title": f"{left} (merged)",
                    "merged_description": "Merged description.",
                    "merged_body": "Merged body preserving both entries.",
                }
            )
        relation = "overlapping" if pair in OVERLAP else "distinct"
        return _verdict_response(
            {
                "relation": relation,
                "confidence": 0.85 if relation == "overlapping" else 0.9,
                "rationale": "related but distinct" if relation == "overlapping" else "different",
                "merged_title": "",
                "merged_description": "",
                "merged_body": "",
            }
        )

    if "warrant a 'related' link" in user:
        source = re.search(r"Source memory:\nid: (\S+)", user).group(1)
        candidate_ids = [cid for cid in re.findall(r"id: (\S+)", user) if cid != source]
        proposals = [
            {"target_id": cid, "confidence": 0.9, "rationale": "clearly related"}
            for cid in candidate_ids
            if frozenset((source, cid)) in MISSING_LINKS
        ]
        return _verdict_response({"proposals": proposals})

    if "Cluster the near-synonyms" in user:
        return _verdict_response(
            {
                "clusters": [
                    {"canonical": "kubernetes", "variants": ["k8s"], "rationale": "same platform"},
                    {
                        "canonical": "machine-learning",
                        "variants": ["ml"],
                        "rationale": "same field",
                    },
                ]
            }
        )

    raise AssertionError(f"unexpected LLM request: {user[:120]}")


def make_client() -> Client:
    return Client("sk-or-test", backoff_base_s=0)


def make_curator(client: Client, tools: MCPToolset, store: Path, tmp_path: Path, **kwargs):
    return MemoryCurator(
        client,
        tools,
        model="cheap/model",
        store=str(store),
        report_dir=tmp_path / "reports",
        transcript_dir=tmp_path / "runs",
        **kwargs,
    )


def toolset(python_exe: str, store: Path) -> MCPToolset:
    return MCPToolset(python_exe, fake_server_args(), cwd=store)


class TestFullRun:
    @respx.mock
    def test_finds_dupes_links_tags_and_writes_drafts(
        self, python_exe: str, curation_store: Path, tmp_path: Path
    ) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=canned_llm)
        client = make_client()
        with toolset(python_exe, curation_store) as tools:
            result = make_curator(client, tools, curation_store, tmp_path).curate()
            drafts = tools.call_json("list_memories", {"status": "draft"})
            draft_docs = [tools.call_json("get_memory", {"id": d["id"]}) for d in drafts]

        # -- dupes --
        confirmed = {tuple(sorted(f.pair)) for f in result.duplicates if f.relation == "duplicate"}
        assert confirmed == DUP_GOLD
        overlap = {tuple(sorted(f.pair)) for f in result.duplicates if f.relation == "overlapping"}
        assert overlap == OVERLAP
        assert len(result.drafts_created) == 2

        # -- drafts are agent-authored and carry the Supersedes line --
        assert len(drafts) == 2
        assert all(d["source"] == "agent" and d["status"] == "draft" for d in drafts)
        for doc in draft_docs:
            assert re.search(r"Supersedes: \S+, \S+", doc["body"])

        # -- links (report only, no writes) --
        found_links = {frozenset((f.source, f.target)) for f in result.links}
        assert found_links == MISSING_LINKS

        # -- tags --
        canonical = {f.canonical: f.variants for f in result.tags}
        assert canonical["kubernetes"] == ["k8s"]
        assert canonical["machine-learning"] == ["ml"]

        # -- report --
        assert result.report_path is not None and result.report_path.exists()
        report = result.report_path.read_text(encoding="utf-8")
        assert "## Near-duplicates" in report
        assert "## Suggested `related` links" in report
        assert "## Tag canonicalization" in report

    @respx.mock
    def test_dry_run_makes_no_writes(
        self, python_exe: str, curation_store: Path, tmp_path: Path
    ) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=canned_llm)
        client = make_client()
        with toolset(python_exe, curation_store) as tools:
            result = make_curator(
                client, tools, curation_store, tmp_path, dry_run=True
            ).curate()
            drafts = tools.call_json("list_memories", {"status": "draft"})

        # still detects the duplicates, but writes nothing and creates no drafts
        confirmed = {tuple(sorted(f.pair)) for f in result.duplicates if f.relation == "duplicate"}
        assert confirmed == DUP_GOLD
        assert result.drafts_created == []
        assert drafts == []
        assert all(f.draft_id is None for f in result.duplicates)

    @respx.mock
    def test_single_pass_skips_others(
        self, python_exe: str, curation_store: Path, tmp_path: Path
    ) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=canned_llm)
        client = make_client()
        with toolset(python_exe, curation_store) as tools:
            result = make_curator(client, tools, curation_store, tmp_path).curate({"tags"})
        assert result.passes == ["tags"]
        assert result.duplicates == []
        assert result.links == []
        assert result.tags  # tag pass ran


class TestDedupeScoring:
    @respx.mock
    def test_precision_recall_baseline(
        self, python_exe: str, curation_store: Path, tmp_path: Path
    ) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=canned_llm)
        client = make_client()
        with toolset(python_exe, curation_store) as tools:
            result = make_curator(client, tools, curation_store, tmp_path).curate({"dupes"})
        labels = json.loads((curation_store / "labels.json").read_text(encoding="utf-8"))
        scores = dedupe_precision_recall(result.duplicates, labels)
        assert scores["precision"] == 1.0
        assert scores["recall"] == 1.0
        assert scores["tp"] == 2 and scores["fp"] == 0 and scores["fn"] == 0

    def test_false_positive_lowers_precision(self) -> None:
        labels = {"duplicates": [{"pair": ["a", "b"], "relation": "duplicate"}]}
        findings = [
            DuplicateFinding(("a", "b"), "duplicate", 0.9, "r"),
            DuplicateFinding(("c", "d"), "duplicate", 0.9, "r"),  # not in gold → FP
        ]
        scores = dedupe_precision_recall(findings, labels)
        assert scores["precision"] == 0.5
        assert scores["recall"] == 1.0


class TestReportRendering:
    def test_render_report_structure(self) -> None:
        result = CurationResult(
            run_id="abc123",
            store="C:/store",
            dry_run=False,
            passes=["dupes", "links", "tags"],
            duplicates=[
                DuplicateFinding(("m1", "m2"), "duplicate", 0.95, "same", draft_id="merged-1"),
                DuplicateFinding(("m3", "m4"), "overlapping", 0.7, "related"),
            ],
            links=[LinkFinding("m5", "m6", 0.8, "linked", ["ml"])],
            tags=[TagFinding("kubernetes", ["k8s"], "same")],
            drafts_created=["merged-1"],
            candidate_pairs=5,
        )
        report = render_report(result)
        assert "merged-1" in report
        assert "`m5` ↔ `m6`" in report
        assert "Canonical `kubernetes` ← `k8s`" in report
        assert "drafts created: 1" in report


class TestRunCli:
    @respx.mock
    def test_run_command_end_to_end_prints_pr(
        self,
        python_exe: str,
        curation_store: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        respx.post(f"{BASE}/chat/completions").mock(side_effect=canned_llm)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")  # CLI builds its own keyless Client
        result = CliRunner().invoke(
            app,
            [
                "run",
                "memory-curator",
                "--store",
                str(curation_store),
                "--model",
                "cheap/model",
                "--server-cmd",
                python_exe,
                "--server-arg",
                str(FAKE_SERVER),
            ],
        )
        assert result.exit_code == 0, result.output
        assert "precision 1.00" in result.output
        assert "recall 1.00" in result.output
        assert "drafts:" in result.output
        assert "report:" in result.output

    def test_unknown_agent_fails(self) -> None:
        result = CliRunner().invoke(app, ["run", "not-an-agent", "--store", "."])
        assert result.exit_code == 1
        assert "unknown agent" in result.output
