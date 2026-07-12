# Rubric — long video transcript summarization (strict, deduction-based)

Score each dimension **1–5**. **Do not default to 5.** A 5 means you genuinely could not improve
the summary; most competent summaries land at **3 or 4**. Start each dimension at 5 and **deduct**
for the specific faults below, then give a one-sentence justification naming the concrete fault
(or why none applies). Length is not quality — a longer summary earns nothing unless it adds
faithful coverage.

## Known judge biases (correct for these consciously)
- **Leniency / saturation.** Absolute 1–5 scoring drifts toward 5. Resist it: if you cannot point
  to a specific strength that justifies a 5, it is a 4 or lower.
- **Verbosity bias.** Do not reward length. Over the ~250-word target with filler → deduct on
  conciseness, not credit on coverage.
- **Self-preference.** Judge substance against the transcript, not stylistic familiarity.

## Dimensions

### coverage — did it capture the main points across the WHOLE video?
Start at 5, then:
- **−1** for each major section or key point omitted.
- **−2** if it summarizes only the first third / opening and drops the later material.
- Cap at **2** if it misses the video's central thesis or conclusion.

### faithfulness — is every claim supported by the transcript? (no hallucination)
Start at 5, then:
- **−2** for any invented fact, figure, name, or date not in the transcript.
- **−1** for each materially wrong number/quote, or a citation `[MM:SS]` that does not support its claim.
- **−1** for over-generalizing a hedged/specific statement into a broad claim.
- Cap at **2** if any hallucinated claim would mislead a viewer.

### conciseness — tight, on-target, no filler?
Start at 5, then:
- **−1** if clearly over the ~250-word target without added coverage.
- **−1** for repetition, hedging, or throat-clearing ("In this video, the speaker discusses…").

### structure — organized and scannable for the content?
Start at 5, then:
- **−1** if it is an undifferentiated wall of text where headers/bullets were warranted.
- **−1** if the order is illogical or jumps around relative to the video.
- **−1** if timestamp citations are missing where specific claims are made.
