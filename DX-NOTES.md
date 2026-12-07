# evalkit DX Notes: What Was Fixed, and How It Can Be Done Better

From the `/devex-review` of **2026-11-19** (overall **5/10** before the fixes). Evidence: **14 captured CLI runs** (exit code, stderr), DOM checks of `report.html` / `metrics.html` in a real browser at **1440 px** and **375 px**, and a read of the code and docs.

evalkit is a single-user lab tool, so "developer" here means two readers: you at a terminal, and an agent (Claude Code, the `/eval-lab` skill, background scripts) that reads every message literally.

## Fixed on 2026-11-19 (evalkit 2.1.0)

| # | Problem found | Fix | Verified |
|---|---|---|---|
| 1 | No terminal + a missing choice printed the whole menu, then crashed with `EOFError` (the worst kind of error for an agent: it names nothing to do) | `NEEDS_TTY` error naming every missing flag; also catches `EOFError`, because on Windows a stdin redirected from NUL claims to be a terminal | 3 cases exit 2 with the flags listed |
| 2 | `--report` / `evalkit.metrics` on a missing folder: raw `FileNotFoundError` traceback | `NO_RUN`, exit 4, with the fix | both exit 4 |
| 3 | `--estimate` with an unknown model: `unknown: ['nosuch']`, no hint | same `UNKNOWN_CHOICE` as a run, listing valid keys | exit 2 |
| 4 | No error codes, every failure exit 1 | `fail(code, what, fix, exit)` helper: stable codes, exit 2 usage / 3 environment / 4 missing; table in evalkit/README "Errors" | all paths re-run |
| 5 | Report's Errors table (18 columns of mostly zeros) made the page 1677 px wide at 1440 | only categories that had errors; every table wrapped in a scroll box | 1425/1440 desktop, 375/375 phone |
| 6 | Docs stale: 16 categories, missing `--estimate`/`--list-json`/`--accel`/`--parallel`/`--kv`/probe; top README pointed at an old hand-started server | README rewritten: first run, commands, parallel, errors, configuration, troubleshooting; top README points to it | read through |
| 7 | `--report` did not rebuild metrics or republish | `--report` rebuilds both pages; `--publish` copies them to the Desktop | ran on run 20261119-1727 |
| 8 | Small: no `--version`, `--reasoning` undocumented, `--kv` help said "F4's", bad `--parallel` printed the Plan first, hard-coded machine paths, no dependency pins | `--version`, help texts, validation before the Plan, `EVALKIT_*` env overrides, `requirements-lock.txt` | `--help`, unit checks |

## Incident: Gemma 4 12B ran 2x slower with "many requests at once" (round 2c, 2026-11-19)

Round 2c served Gemma 4 12B with **32 requests at once** and a **32k shared cache** (`q8_0`). On real eval prompts one layer sat on the CPU, each request generated **~1.9 tok/s**, the GPU idled at **~21%**, and the model was on course for **~60 min** against **26 min** with the default 4 slots. The run was stopped at **10:21 PM** after Qwen3.5 9B (**228/359 in 609 s**, **1.6x** faster than 4 slots).

Root cause: probe v1 measured toy prompts (4 short prompts, 160-token answers) and only tokens/sec. It chose a **16k pool** that starved on real items in round 2b (**789 cache-full events**, **467 retries**), and the **32k pool** used instead pushed a layer off the GPU. v1 never looked at failures, only speed.

Fix: probe v2 (real prompts, failure-aware, also tries half the slots; see below), plus `--status` warnings for CPU layers and cache-full events during a run. Not yet re-measured: Gemma 4 12B's best clean setting under v2.

## How it can be done better: status (2.2.0, 2026-11-19)

| # | Recommendation | Status | Where |
|---|---|---|---|
| 1 | Put the lab under git; record the code version per run | done | git repo (baseline `5aa35e7`); `run.json` `code` {evalkit, git, dirty} |
| 2a | Check the environment before the menus | done | GPU check before any menu, Docker check right after categories (`run.py` `check_gpu`, `check_docker`) |
| 2b | Detach by itself | done | `--detach` (DETACHED_PROCESS + breakaway from the shell's job) |
| 2c | Status command | done | `--status [RUN_DIR]`, `--json`; `run.json` written at start and per model |
| 2d | Cooperative cancel | done | `--skip KEYS`, `--finish` (files in the run folder, read between models; report still written) |
| 2e | Structured output | done | `--json` errors (RFC 9457-style), `result.json` per run |
| 3 | Watchers never act on a timeout | done (docs) | README "Helper scripts and watchers"; 2a-2d remove the need for watchers |
| 4 | Realistic parallel probe | done | `parallel_probe.py` v2: 72 real prompts, failure-aware choice, slot cap and half |
| 5 | Contract tests | done | `tests/test_evalkit.py`: 19 tests incl. error codes, goldens, report overflow at 1440 px |
| 6 | Configuration in one place | done | `evalkit/config.py`, `evalkit.toml(.example)`, `--show-config` |
| 7a | Honest first-run time / prefetch | done | README "First run"; `--prefetch` |
| 7b | Silence harmless warnings | done | filtered in `run.py` `quiet_known_warnings` (`EVALKIT_SHOW_ALL_WARNINGS=1` shows them) |
| 7c | CHANGELOG | done | `CHANGELOG.md` |

## Still open

- **Re-probe with v2 before the next parallel round.** v1's numbers (`runs/parallel-probe-20261119-2025`) overstate every model. Expect Gemma 4 12B to land on 16 slots or stay at 4.
- **Skip the model that is running now.** `--skip` only affects queued models; stopping the current one still means `--finish` (after it) or a kill. A cooperative "abort current model" would need Inspect's cancel path.
- **`--json` for a whole run's stdout** (progress events), not only errors, `--status` and `result.json`.
- **The `/eval-lab` skill** still launches with `run_in_background` + `--yes`; it should use `--detach` and `--status`, and report progress from `--status --json`. Not changed yet: skill edits go through the task-observer review and staging (observations 0001-0004 carry it).
- **A Stop/PostToolUse hook** that confirms a stopped background task left no processes behind (observation 0004, second instance): outside evalkit, in the Claude Code setup.
- **Verified live (10:42 PM):** a detached 2-question run (gemma-e2b, fresh_puzzles) finished with report, metrics, publish, `result.json` and `--status` "finished". Not yet verified: `--detach` surviving the end of a Claude Code session.

## Scores

Before: **5/10**. After 2.1: about **6**. After 2.2 (expected, re-audit to confirm): getting started **7**, CLI **8**, errors **8** (codes, fixes, `--json`; no CAP4), docs **8**, upgrade path **6** (git + changelog + run provenance), dev environment **6** (tests, lock, config), measurement **7** (`--status`, `result.json`). Overall about **7**.
