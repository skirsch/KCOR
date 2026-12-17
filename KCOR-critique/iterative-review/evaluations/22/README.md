# Round 22 evaluation plan

**Completed.** All nine paths and twelve original responses are available. The [convergence report](round22-convergence.md) compares the findings and documents deviations from the planned blinding. The [run record](round22-run-record.json) identifies the inputs, reviewer contexts and hashes.

This round evaluates the current KCOR method and paper. It is independent of the Czech alpha sensitivity analysis.

## Frozen editions and question

- Starting edition: `work/kcor-review-candidates/m184`.
- Current edition: `work/kcor-review-candidates/m185`.
- The archived comparison includes the [file-level diff](m184-m185.diff) and [changed-file hashes](changed-files.json).
- Verification covered the complete [m184 input manifest](m184-input-manifest.json) and [m185 input manifest](m185-input-manifest.json).
- Review question (same as round 21): “Examine KCOR closely. What, if anything, is wrong that matters to the validity of the method or its results, and how would you fix it? Distinguish substantive flaws from minor corrections, and do not propose unnecessary redesigns.”
- Model: GPT-6.2 Astra, XHigh reasoning, for every reviewer and turn.

## Design: compare full blindness with midpoint disclosure

Run three independent repetitions of each established path:

1. **A — Fully blind current-edition review.** Fresh reviewer sees only m185 and the review question, and remains blind to earlier objections, m184, and the diff throughout.
2. **B — Same-context midpoint disclosure.** Fresh reviewer first reviews m184 without being told about a later edition or prior review. After its answer is captured verbatim, disclose m185 and the exact m184→m185 diff in the same conversation; ask the same review question again and have it reassess its findings against the updated edition.
3. **C — Fresh handoff.** A new reviewer receives the corresponding B review verbatim, the same diff, and m185 in a new context, then gets the same review question.

The midpoint-disclosure condition tests how the same reviewer’s findings change after learning about the update. The fully blind arm tests whether m185’s issues surface without that context. The handoff arm tests whether prior findings survive transfer to a fresh reviewer. Keep each repetition’s outputs separate and verbatim; do not mix other reviewers’ answers into contexts.

## Analysis

After all nine paths are captured, compare distinct checkable claims by location and evidence. Track which findings occur in m184, whether the m184→m185 changes address them, whether they recur in blind m185 reviews, and how B/C reassess them. Record new, persistent, resolved, partly resolved, unsupported, or uncertain findings. No review suggestion is adopted automatically; this round is evaluation only.

The convergence report links each original review by repetition and condition.

See the [post-review decisions](post-review-revisions.md) for the corrections made in m186 and the recommendations still under discussion.
