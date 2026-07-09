# Rubric — video transcript summarization

Score the candidate summary on each dimension as an integer **1 (poor) to 5 (excellent)**, with a
one-sentence justification citing concrete evidence from the transcript or summary.

## Known judge biases (correct for these consciously)

- **Verbosity bias.** LLM judges tend to reward longer answers. Do **not** — a longer summary that
  adds no coverage should score *lower* on conciseness, not higher on coverage. Length is only
  merited by additional faithful coverage.
- **Self-preference bias.** Judges over-reward answers written in their own style. Judge substance
  against the transcript, not stylistic familiarity. (The harness already routes each contestant to
  a *different-family* judge, but score as if you did not know who wrote the answer.)
- **Position/citation theatre.** Timestamp citations that do not actually support the claim are
  worse than none — treat unsupported `[MM:SS]` tags as faithfulness failures, not structure wins.

## Dimensions

### coverage — did it capture the transcript's main points?
- **5** — every major point and conclusion is represented; nothing important is missing.
- **3** — the gist is there but one or two significant points are dropped.
- **1** — misses most of the substance or fixates on a minor tangent.

### faithfulness — is every claim supported by the transcript? (no hallucination)
- **5** — all claims are grounded; citations point at genuinely supporting moments.
- **3** — mostly grounded, but one claim is embellished or a citation is loose.
- **1** — invents facts, numbers, or conclusions not present in the transcript.

### conciseness — is it tight, with no filler or repetition?
- **5** — every sentence earns its place; no redundancy or hedging.
- **3** — readable but padded; some repetition or throat-clearing.
- **1** — bloated, repetitive, or burying the point in filler.

### structure — is it well organized and easy to scan?
- **5** — logical order, effective use of Markdown (headers/bullets) suited to the content.
- **3** — serviceable but flat or slightly disorganized.
- **1** — a wall of text or a disjointed jumble.
