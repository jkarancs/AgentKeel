# Measuring the price/performance of agent workloads

> **Status: skeleton.** Structure, charts, and finding-slots are wired; the bracketed numbers get
> filled from a real sweep (`agentkeel evals run` → `agentkeel evals report`). Prose is the
> human's to write; this is blog post #1 in the roadmap's P20 writing pipeline.

---

## The hook (1 paragraph)

Everyone picks an LLM for their agent by vibes or by whatever was in the last blog post. But an
agent *job* — summarize a transcript, dedupe a memory store, extract fields — has a measurable
best model, and it is usually **not** the frontier one. This post builds a small eval harness and
answers, with numbers: *which model should each agent job use, and what does it cost?*

## Why evals, why now (2–3 paragraphs)

- Evals are the most-screened practical skill and the one with the least public evidence. This is
  the gap-closer.
- The trap: an LLM-as-judge that you never calibrated is a ruler with no markings. Lead with
  trust, not with the pretty chart.
- What "price/performance" means here: **quality × cost × latency**, per job, not a single
  leaderboard number.

## The instrument (method) (2–3 paragraphs + 1 diagram)

- Three suites, deliberately mixed scoring types:
  - `curator-dedupe` — deterministic P/R/F1 over labeled memory pairs (also regression-gates the
    P3 curator).
  - `structured-compliance` — schema-valid-JSON rate + field accuracy (the tool-readiness canary).
  - `vidsavant-summarization` — LLM-as-judge, 1–5 per rubric dimension (coverage, faithfulness,
    conciseness, structure).
- The judge: mid-tier model, **never scores its own family** (cross-family judge or skip). Biases
  named in the rubric header (verbosity, self-preference).
- Calibration first: human scores ~15 outputs blind; report judge–human **Cohen's κ** and
  Spearman ρ. Gate the sweep on **κ ≥ 0.4** — else iterate the rubric. _(That iteration is the
  skill.)_

**Calibration result:** κ = `[FILL]`, ρ = `[FILL]` after `[N]` rubric iterations. Rubric changes
that moved the needle: `[FILL — e.g. adding the anti-verbosity clause]`.

## The matrix (results) (charts + tables)

Models swept (`[N]` across tiers): `[FILL from the shortlist]`. Sweep cost: `$[FILL]` (within the
`$[FILL]` approved estimate).

### Summarization — quality × cost

![summarization quality vs cost](figures/chart-vidsavant-summarization.png)

- `[FILL]` wins on quality (`[score]`); `[FILL]` is the Pareto knee.
- Verbosity note: `[did cheaper models pad answers? did the judge penalize it?]`

### Structured extraction — schema-valid-JSON rate

![structured quality vs cost](figures/chart-structured-compliance.png)

- Schema-valid-JSON rate ranged `[low]%`–`[high]%`. Surprising failures: `[FILL]`.
- Cheapest model that clears `[threshold]%` valid JSON: `[FILL]`.

### Curator dedupe — F1

![dedupe quality vs cost](figures/chart-curator-dedupe.png)

- F1 on the duplicate class: best `[FILL]`. Over-flagging (precision) vs missing (recall)
  behavior: `[FILL]`.

## The deliverable: the recommendation table

_Paste from `agentkeel evals report` (the recommendation table)._

| Agent job | Recommended model | Quality | Δ vs best | $/1k tasks |
|---|---|---|---|---|
| vidsavant-summarize | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| curator-dedupe | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |
| structured tasks | `[FILL]` | `[FILL]` | `[FILL]` | `[FILL]` |

## Findings (bulleted takeaways) (fill after the sweep)

- The frontier model was overkill for `[FILL]` — `[cheaper model]` matched it within `[Δ]` at
  `[N]×` lower cost.
- Latency vs cost don't track: `[FILL]`.
- The judge disagreed with the human most on `[dimension]`; that's the rubric's weak spot.
- One model that looks cheap per-token was expensive per-task because `[verbosity / retries]`.

## Caveats (1 paragraph)

- Temperature 0, single sample/task — v1 doesn't measure variance yet.
- Judge is one model; κ ≥ 0.4 is a floor, not proof. Summarization goldens were human-reviewed
  (`[N]` edited from the frontier drafts).
- No routing/cascades yet (that's P15); this is the measurement, not the optimizer.

## What's next (1–2 sentences)

Point the harness at a self-hosted fine-tune (P7), then rerun the matrix with own-model rows (P9),
then use iso-quality cost cuts to route (P15).

---

_Reproduce: `agentkeel evals estimate --suite all --models <shortlist>` →
`agentkeel evals run --suite all --models <shortlist>` → `agentkeel evals report`._
