# Eval lab plan of record, v2 (2026-11-30)

Replaces the build order of the 2026-11-18 design doc (private);
the five avenues and the hard rules stay (hard tier private, models named exactly, `claude -p` arms isolated with
`--setting-sources=`, publish only scrubbed JSON logs). What changed is what we know and what is on disk.

## What changed since v1

1. **The library.** `~/Dump/Research/ai-evals` (20,583 judged cards, 15 digests) gives the same verdict from six
   categories: *check the measuring instrument before trusting the measurement.* The concrete items for evalkit, in
   the order the digests rank them:
   - scorer self-audit with reference answers and known-wrong answers (RewardAudit: 81 of 185 rule checkers had a
     confirmed high-severity defect) [harnesses-tooling, metrics-scoring];
   - logprob integrity probe before letter-logprob scoring (missing records in streaming, spread on identical
     requests) [harnesses-tooling #1, metrics-scoring #2];
   - grader failures out of the denominator, reported as grader failures [llm-as-judge #1, #8];
   - paired resolution (exact McNemar, paired bootstrap, Holm, paired power) before any ranking claim
     [statistics-uncertainty #1; 11 of 40 leaderboard pairs unresolved];
   - rerun spread next to the CI [statistics-uncertainty #2, benchmarks-capability #1];
   - calibration beyond ECE: Brier against a base-rate reference [metrics-scoring #4];
   - blind (option-only) probe on multiple-choice items [contamination-leakage #1, benchmarks-capability #3];
   - KLD + Same-Top-P with every quant comparison [finetune-quant-evals #1].
2. **The roster.** The 2026-11-30 cleanup left four models: Qwen3.5-4B UD-Q4_K_XL, Nemotron Dory 1.0 4B Q5_K_M,
   Inkling 2 Mini UD-Q4_K_M (+ its uncensored copy), and Qwen3.8 Flash Next UD-Q3_K_XL, which only runs fast on
   Strata (an already-running OpenAI server, 52 tok/s on 3060 + P40). evalkit only knew how to start llama-server.
   Gemma 4, Qwen3.5 9B/35B and Qwen3.8 27B are gone; their past runs stay readable.
3. **Hardware.** Linux, the P40 is in, RAM reads 61 GB. Avenue 5's "wait for the P40" condition is met, but its
   Q8_0 reference weights were deleted, so the quant audit waits for a re-download the user approves.

## Avenues, re-ranked

| # | avenue | v2 status | next concrete step |
|---|---|---|---|
| 1 | Grader audit | **moves into evalkit core (2.4)** | `--audit`: every source's reference must pass, empty and wrong answers must fail |
| 5 | GGUF quality audit | blocked on reference weights | KLD + Same-Top-P + paired equivalence when a Q8_0 is back |
| 4 | Harness vs weights vs SFT | **re-scoped to the card writer** | few-shot prompt (+0.14 Jaccard, measured) vs QLoRA Qwen3.5-4B on `distill/`, scored on the Haiku key |
| 2 | False-"done" detector | waits (fable-bench corpus lost with D:) | rebuild from drydock run logs |
| 3 | Delegation firewall | partly exists as stagehand + drydock | keep the grader outside the delegate's workspace (agent-tool digest: 14% read answers) |

Avenue 4's re-scope is the cheapest real experiment we have: the library pipeline already produced 19,557 train /
1,026 eval examples, a Haiku answer key and a measured prompt-only gain to beat.

## evalkit 2.4.0: the version this plan ships

Theme: **instrument checks**. Built as 15 loops of idea, implement, fix, test (log in `ROADMAP-2.4.md`).

1. Roster: register Qwen3.5-4B and Dory-4B.
2. External OpenAI-server models (Strata Flash Next): evalkit checks, never starts or stops, the server.
3. Logprob integrity probe at the start of every model (5 identical requests, spread, missing records).
4. Scorer self-audit (`--audit`): reference / empty / wrong answer per source through the real scorers, no GPU.
5. Grader failures counted apart from model failures.
6. Paired statistics: exact McNemar, paired bootstrap of the difference, Holm across pairs, MDE / items needed.
7. Calibration: Brier and Brier skill against the base rate, next to ECE.
8. Blind probe (`--blind`): multiple-choice items with the stem hidden; items any model solves blind are flagged.
9. Rerun stability (`--compare RUN...`): per-item flip rate and score spread across runs of one catalog.
10. Run provenance: GGUF sha256 (cached), server build, GPU, driver, Strata engine version.
11. Report: an "Instrument checks" section (probe, audit, blind, resolution).
12. Live run on the new roster.
13. /eval-lab skill and docs for the new flags and the external server.
14. Independent adversarial review of the whole 2.4 diff (one Claude Fable subagent, budget $60), then fixes.
15. Release: version, CHANGELOG, LEARNINGS, tests, merge, tag.

Deferred, with the reason: overlap scan and few-shot exclusion (evalkit uses no few-shot and no training data);
KLD audit (no reference weights on disk); conformal sets and temperature scaling (need a held-out split per model
that 20-item quick runs cannot give); judge-specific checks (evalkit has no model-graded scorer by design).
