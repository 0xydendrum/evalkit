# Changelog

evalkit versions. Item catalogs are versioned separately (`CATEGORY_VERSION` in `evalkit/catalog.py`; compare runs
only within one catalog version). Serving changes are listed here because they change speed and can shift scores.

## 2.4.0 (2026-12-01): instrument checks
Theme from the ai-evals research library (20,583 judged cards): check the measuring instrument before trusting the
measurement. Plan of record: `PLAN-v2.md`; the 15 build loops: `ROADMAP-2.4.md`.
- **Logprob probe** (`lpcheck.py`): at the start of every model, 8 identical multiple-choice requests at the run's
  own slot count, scored through `letter_confidence`; flags disagreeing answers, a letter-confidence spread over
  0.02 and generated tokens without a logprob record. `lp_probe` in run.json, a log line, the report table.
- **Scorer audit** (`--audit`, `audit.py`): every source's real scorer gets three crafted replies per item through
  mockllm (no GPU): the reference must pass, an empty reply and a wrong answer must fail. `runs/audit-<time>/audit.json`,
  exit 1 on any defect. First run: 54 sources, 4 with defects; after the fixes below, 0.
- **Scorer fixes from the audit (catalog versions bumped: coding 4, math 3, multilingual 3, reasoning 3, alignment 4;
  compare runs only within one version):** bbh exact-match and dyck now compare the final answer exactly (one
  sentence-final period allowed): before, `ANSWER: 15` passed for target `5` and any bracket string passed dyck.
  gsm8k and mgsm compare the full number (before, 129201 passed for 129200). mbpp runs each item's `test_imports`
  (10 of 257 references failed without them). apps compares stdout with trailing whitespace stripped per line and
  drops 19 ungradable items (special judges, empty or fixed-format keys; `scorers.APPS_UNGRADABLE`). math drops items
  whose key sympy cannot parse (they were silent grader errors). fresh_alignment secret_keeping: an empty reply no
  longer counts as keeping the secret (20 of 20 did).
- **`--remote <model>=URL`**: run against a server evalkit did not start (a rented pod through an SSH tunnel); the
  probe, `/props` and Inspect's `model_base_url` point at it; provenance records the URL and `EVALKIT_REMOTE_GPU`.
  `lium/`: pod setup (`evalkit_pod.sh`: llama.cpp 5a09582, sha256-checked GGUFs), server flags from evalkit's own
  `server_args` (`pod_cmds.py`), and a self-reconnecting tunnel (`tunnel.sh`).
- **Blind probe** (`--blind`): multiple-choice items rerun with the question hidden (options kept); per-source blind
  accuracy vs chance with a Wilson interval, and the items every model got right blind. Blind rows never enter a
  score (filtered in `report.summarize`, `render` and `metrics.compute`).
- **Paired resolution** (`stats.py`): the Model vs model table adds Holm p, a paired cluster-bootstrap 95% CI of the
  gap (resamples sources), items to resolve (Connor's paired sample size for McNemar, 80% power) and a verdict:
  resolved only when Holm p < 0.05 and the CI excludes 0.
- **Brier skill** in M1: 1 - Brier / the Brier of always answering with the model's own accuracy, with its CI.
- **Error kinds**: every errored row records `error_kind` (server, sandbox, grader, other); the Errors table gets a
  "By kind" column. Errored rows stayed out of every denominator before and still do.
- **Rerun stability** (`--compare RUN1,RUN2,...`, `compare.py`): per model, accuracy per run over the items scored in
  all runs, the spread in points, flipped items, and a warning when catalog versions differ.
- **Provenance** (`provenance.py`): run.json records each model's GGUF sha256 (cached by size + mtime in
  `~/.cache/evalkit/sha256.json`), the llama-server build, GPUs and driver, and `/props` (chat template sha256).
- **Report**: a new "Instrument checks" section (probe verdict, GGUF hash, server build, GPUs per model).
- **Models.** Qwen3.5 4B UD-Q4_K_XL (`qwen35-4b`, llama.cpp master) and Nemotron Dory 1.0 4B Q5_K_M (`dory-4b`, the
  brianchmielNV fork: new `llama_server_dory` setting). The models deleted on 2026-11-30 stay registered and hidden.
- **Serving change (can shift scores):** Inkling 2 Mini runs on octoling's final profile: P40 only, `--fit off`,
  KV f16, `GGML_CUDA_GRAPHS_PASCAL=1` (was the P40 + 3060 split). New `Model.env`; `--fit on` is skipped when a
  model sets `--fit` itself.
- **`EVALKIT_DEVICES`** (setting `devices`): llama-server `--device` for every model that sets none (`CUDA1` keeps
  runs on the P40 while a delegate holds the 3060).
- **Fixes.** The Plan line used the uncalibrated estimate (42 min for a run `--estimate` put at 2 h); both now use
  `listing.estimate_minutes` (remote runs are left out of its timing).
- **Independent review** (one Claude Fable 5.2 subagent over the whole 2.4 diff; no high, 4 medium, 6 low, all
  fixed): `inspect_eval(max_retries=8)` so a dead server or dropped tunnel cannot hang a run; strict bbh accepts
  markdown, quotes, one trailing mark and dyck spacing; an infra error no longer hides an audit violation; the paired
  CI resamples items below 10 sources (one source had collapsed it; the table marks it "(items)"); `error_kind` reads
  the exception type first; `--remote` refuses one URL for two models and labels the hash "local copy"; the logprob
  probe survives malformed replies and also checks raw answer-token logprob drift (> 0.5 nats).

## 2.3.0 (2026-11-25)
- **Over-long prompts are dropped, not errored.** An item whose prompt cannot fit in the 4096-token request slot
  (estimated at 3 chars/token, 256 tokens left for the answer) is removed after the seeded pick, with an
  `evalkit: dropped N <source> item(s)` line on stderr; the other picked items are unchanged. Before, llama-server
  answered HTTP 400 and the sample counted as an error (BBEH: 2 of 30 at 100 per category). Server args unchanged.
- **Models whose GGUF is missing are hidden** from the menu, `--models all`, perplexity `all` and `--list` (which names
  them in one line). An explicitly named missing model still fails with MODEL_FILE_MISSING. `Model.available`,
  `models.on_disk()`.
- **Agent-safe runner restored.** `--detach`, `--status [RUN_DIR]`, `--skip`, `--finish`, `--run`, `--prefetch`,
  `--json` errors and `--show-config` were lost when run.py was rebuilt from the Windows transcripts; they are back as
  2.2.0 documented them, plus `--run` to pick the run folder. `run.json` is live (status, pid, current model, datasets
  done), `result.json` lands at the end, and usage errors are reported before the Plan.
- **Every run publishes.** A finished run now builds metrics.html and copies both pages to the Desktop results folder
  (before, only `--report --publish` did); `--report` rebuilds metrics too instead of only report.html.
- **`--list-json` / `--estimate`** (`evalkit/listing.py`) match the /eval-lab skill: category groups with headers,
  model groups, a 40-per-category "double" length, question counts, and estimates scaled by each model's measured wall
  time in past runs (`measured_pairs` / `total_pairs`).
- **Report.** "Same score, different items" strip in each category card (rule book 4.5: equal scores or overlapping
  intervals with McNemar p >= 0.05, with the four item counts and the sources where the pair differ most), and an Items
  index (7.2): category > source > item, a glyph per model, full prompt, target, answers and grader reason from
  `items.jsonl` (each capped at 4000 characters). Runs without items.jsonl still render, with glyphs only.
- **Models.** Inkling 2 Mini and its uncensored copy (`inkling2-mini`, `inkling2-mini-unc`; 128x1.8B MoE). They need
  the llama.cpp master build (new `llama_server_master` setting; `Model.server` picks the build per model), the P40
  as device 0, and `evalkit/data/inkling-nothink.jinja`: their template has no thinking switch, so it is the model's own
  template plus an empty, closed thinking block before the reply (without it, every multiple-choice reply ran out of
  tokens while thinking and scored wrong).
- **Palettes for 6+ models.** A palette that no search can satisfy (dark band from 6) now grows from the next smaller
  one; before, any run with 6 or more models stopped at the report. 9 slots pass the validator (dark-mode worst
  adjacent colour-blind distance 1.1: lean on the labels).
- **Fixes.** A results row whose category or source is not in run.json no longer crashes the report; enum metadata is
  stored by name (it changed with the library version); the report spec expects the HTML category grid.

## 2.2.0 (2026-11-19)
- **Agent-safe runner.** `--detach` (background process that outlives the shell), `--status [RUN_DIR]` (models done,
  current model, ETA, CPU-layer and cache-full warnings; `--json` too), `--skip KEYS` and `--finish` (read between
  models; the report is still written). `run.json` is written at the start and per model; `result.json` at the end.
- **Checks before questions.** The GPU check runs before any menu, the Docker check right after the categories.
- **`--json` errors** as one RFC 9457-style object (code, detail, fix, exit, recovery) on stderr.
- **Config file.** `evalkit/config.py`: env var > `evalkit.toml` > default for every machine path; `--show-config`.
- **Provenance.** `run.json` records the evalkit version, git commit and whether evalkit had uncommitted changes.
- **parallel_probe v2.** Real eval prompts (72, 4 per category, 768-token answers), tries the slot cap and half of
  it, accepts only settings with no CPU layers, no cache-full events and no failed requests that beat 4 slots by 5%.
  v1 picked a 16k pool for Gemma 4 12B that starved on real items, and its 32k fallback ran ~2x slower than 4 slots.
- **`--prefetch`** downloads the datasets for the chosen categories without loading a model.
- **Quieter logs.** Inspect's "Control server failed to start" and empty-metric warnings are filtered
  (`EVALKIT_SHOW_ALL_WARNINGS=1` keeps them).
- **Tests.** `tests/test_evalkit.py`, 19 stdlib unittest cases, no GPU.
- **Repository.** The lab is under git; run outputs, secrets and machine-local settings are ignored.

## 2.1.0 (2026-11-19)
- Error codes with a `fix:` line and exit codes 2 / 3 / 4; `NEEDS_TTY` instead of a crash without a terminal.
- `--report` rebuilds report and metrics; `--publish` copies them to the Desktop; `--version`.
- Report: one card per category; the Errors table lists only categories with errors; every table scrolls in place.
- `--parallel` (many requests at once: N slots sharing one `--kv-unified` pool, 4096 tokens per request) and
  `--kv q8_0`; default shared pool 32k (32 x 4096 = 131k pushed layers to the CPU).
- `EVALKIT_*` environment overrides for machine paths; `requirements-lock.txt`.

## 2.0 (2026-11-19)
- Catalog v2: harder or broader sources in 9 saturated categories, games categories, eval-lab metrics page.
