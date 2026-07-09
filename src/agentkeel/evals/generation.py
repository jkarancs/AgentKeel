"""Contestant prompt construction — shared by the runner and the cost estimator.

Keeping this in one place means ``evals estimate`` projects cost from *exactly* the prompts
the sweep will later send. Generation mode follows the suite's scoring type:

* ``dedupe`` reuses the P3 curator's ``_dup_messages`` + ``DuplicateVerdict`` schema (so the
  suite regression-gates the curator), and the runner drives it via ``complete_structured``.
* ``structured`` and ``judge`` send ``system_prompt`` + the rendered template as plain text; the
  runner drives them via ``complete`` (unaided — the structured suite measures whether the model
  produces schema-valid JSON on its own, the tool-readiness canary).
"""

from __future__ import annotations

import math

# The dedupe suite deliberately reuses the curator's prompt + verdict schema (P3 → P4 seam).
from agentkeel.agents.memory_curator import _dup_messages
from agentkeel.evals.suite import Suite, Task
from agentkeel.types import Message


def contestant_messages(suite: Suite, task: Task) -> list[Message]:
    """The messages a contestant model is asked to complete for one task."""
    if suite.scoring == "dedupe":
        return _dup_messages(task.metadata["left"], task.metadata["right"])
    messages: list[Message] = []
    if suite.system_prompt:
        messages.append(Message(role="system", content=suite.system_prompt))
    messages.append(Message(role="user", content=suite.render_prompt(task)))
    return messages


def approx_tokens(text: str | None) -> int:
    """Rough token count for cost projection (~4 chars/token). Estimation only, never billing."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def messages_tokens(messages: list[Message]) -> int:
    """Approximate prompt tokens for a message list, with a small per-message overhead."""
    return sum(approx_tokens(message.content) for message in messages) + 4 * len(messages)
