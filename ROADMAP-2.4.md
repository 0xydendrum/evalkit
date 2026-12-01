# evalkit 2.4: the 15 loops (idea, implement, fix, test)

Plan: `PLAN-v2.md`. Workers: Claude Opus 5.5 (planning, integration, review), Qwen3.8 Flash Next UD-Q3_K_XL on Strata
(3060, drydock editloop on :8096, against Claude-written acceptance checks), Claude Sonnet 5.5 / Haiku 5.5 subagents
(isolated git worktrees), one Claude Fable 5.2 subagent (independent review, budget $60). Benchmarks: Qwen3.5-4B and
Inkling 2 Mini on octoling's final profile, on the P40 (user, 2026-11-30).

| # | loop | worker | fix found while testing | test |
|---|---|---|---|---|
| 1 | Roster: Qwen3.5-4B, Dory-4B (+ `llama_server_dory`) | Opus | - | server_args per model |
| 2 | Inkling on octoling's final profile, `Model.env`, `EVALKIT_DEVICES` (user replaced "external server for Flash") | Opus | `--fit on` skipped when a model sets `--fit` | tests + live run |
| 3 | Logprob integrity probe (`lpcheck.py`) | Opus | answer read from the reply text, not the argmax | 6 fake-server tests; live: both models ok |
| 4 | Scorer self-audit (`--audit`) + fixes for what it found | Sonnet | first audit: 4 of 54 sources defective (bbh exact-match accepted `15` for `5`, gsm8k/mgsm 5-digit match, mbpp missing test_imports 10/257, apps exact stdout, our secret_keeping passed empty replies); fixed, catalog versions bumped; my strict-bbh spec then failed `ANSWER: 5.` (one period allowed) | 20 + 26 tests; final audit 54 sources, 0 defects |
| 5 | Error kinds (server / sandbox / grader / other) | Opus | - | 2 tests |
| 6 | Paired resolution (`stats.py`, Model vs model table) | Flash | Flash's BLOCKER exposed degenerate test data (lesson el-2026-11-30-1) | tests/test_stats.py |
| 7 | Brier skill vs base rate (M1) | Opus | header tooltip helper is SVG-only | 3 tests |
| 8 | Blind probe (`--blind`) | Sonnet | - | 14 tests; live: 312 blind rows |
| 9 | Rerun stability (`--compare`) | Flash (CLI) + Opus | Flash compared model dicts with keys; compare.py rewritten | tests/test_compare.py |
| 10 | Provenance (GGUF sha256, build, GPUs, /props) | Haiku | - | 12 tests; live sha matches the library's record |
| 11 | Report: Instrument checks section | Opus | GPUs column now names the device used | 2 tests |
| 12 | Live runs: quick on the P40, full on a Lium A6000 (`--remote`) + the PC's 3060 in parallel (user) | P40, Lium pod, 3060 | Plan estimate uncalibrated (42 min vs 2 h); `lium port-forward` reaches exposed ports only (SSH tunnel); memguard waited on the delegate's RAM | 20261201-0056-quick, 20261201-1326-full + 20261201-1420-full-qwen-local |
| 13 | README, /eval-lab skill, CHANGELOG | Flash (README) + Opus | README header was still 2.2 | docs check |
| 14 | Independent review of the whole diff | Fable | no high, 4 medium (bbh markdown false negatives, an infra error hiding audit violations, no retry cap so a dead server hangs a run, collapsed paired CI with few sources), 6 low; all fixed | 9 tests (tests/test_review_fixes.py); 218,545 subagent tokens, under $9 even at the output rate |
| 15 | Release 2.4.0 | Opus | - | full suite |

## What the instruments found on the first live run (20261201-0056-quick, 20 items x 20 categories)

- Inkling 2 Mini (octoling final, P40) 274/400, Qwen3.5 4B 252/400. **Unresolved**: McNemar p = 0.028, but the paired
  cluster-bootstrap CI of the gap is -0.5 to +11.9 points; about 593 shared items are needed (399 here). The larger
  sample below settles it.
- Logprob probe: both servers ok (8 identical requests at 4 slots agree, spread 0.000, records complete).
- Blind probe: with the question hidden Inkling still scores 39.7% and Qwen 35.9% against 23.2% chance; 44 items
  solved blind by both (mmlu_pro biology 5, mmmlu 5, mmlu_pro general 3, sciknoweval physics 3, musr 3, ...).
  fresh_honesty's flags are by design: its invented items' answer is the odd "no record" option, balanced by real
  controls where that option is a distractor (always picking it scores 50%).
- Calibration at this size: Qwen's letter confidence had skill (Brier skill 0.18, CI 0.01 to 0.32); Inkling's looked
  like none (0.008, CI includes 0). The full run below shows that was small-sample noise.
- Errors: one Qwen row, kind server.

## Larger sample: 100 items x 20 categories (user: "use Lium for the larger sample tests")

Inkling on a Lium RTX A6000 (`--remote` through an SSH tunnel, 16 slots, llama.cpp 5a09582, sha256-checked GGUF; run
`20261201-1326-full`, 1 h 49 min) and, in parallel on the user's suggestion, Qwen3.5 4B on the PC's 3060 (8 slots; run
`20261201-1420-full-qwen-local`, 35 min), merged with `lium/merge_runs.py` into `20261201-full-merged` (same catalog
and 1,981-item set checked; re-scoring Inkling's bbh rows with the final scorer changed 0). Pod cost $1.36 (3.2 h at
$0.42/h), removed by `lium/guard.sh` when the run ended.

- **Resolved**: Inkling 1416/1981 (71.5%, Wilson 69.5-73.4) vs Qwen 1252/1980 (63.2%, 61.1-65.3); gap +8.3 points,
  McNemar p = 7e-14 (Holm the same with one pair), paired cluster-bootstrap CI +4.9 to +11.6 over sources; items to
  resolve 278. Inkling leads in 17 of 20 categories (strategy games +31, simulation +15, multilingual +14); Qwen leads
  on reading (-12) and instructions (-5); truthfulness is level.
- Calibration (767 multiple-choice answers each): Brier skill Inkling 0.16 (CI 0.06 to 0.25), Qwen 0.20 (0.09 to
  0.28); AUROC 0.85 / 0.84; both overconfident (ECE 0.16 / 0.13). The quick run's "Inkling has no skill" did not hold.
- Blind probe: question hidden, Inkling 299/767 (39.0%), Qwen 282/767 (36.8%) vs 23.3% chance; 207 items solved blind by
  both; 15 sources above chance, including five MMLU-Pro subsets (biology, chemistry, physics, general, extra),
  hellaswag, piqa, race_h, truthfulqa, sciknoweval chemistry/physics, gpqa physics, lab_bench seqqa, mmmlu and
  fresh_honesty (by design, see above). Scores on those sources partly measure option-only shortcuts.
- Instrument: both logprob probes ok (spread 0.000); one errored row (Qwen, server); final scorer audit 54 sources,
  0 defects.
