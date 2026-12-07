# evalkit 2.4

**Local-model benchmark harness with one HTML report, metrics page, and instrument checks.**

Version: `2.4` · Release date: `2026-12-01` · Instrument checks: logprob probe, scorer audit, blind probe, paired resolution, rerun stability, provenance

What changed between versions: [../CHANGELOG.md](../CHANGELOG.md). Tests: `.venv/bin/python -m unittest discover -s tests`.

> **Core finding:** `evalkit` benchmarks local models by category, writes a self-contained HTML report and metrics page, and verifies the measuring instrument before trusting the measurement.

## TL;DR

- **Benchmark local models by category** across 18 categories, with fixed items, one attempt per item, and no grader model anywhere.
- **Get one report per run** with accuracy cards, Wilson 95% intervals, per-source tables, model-vs-model comparisons, and error notes.
- **Check the harness itself** with logprob probes, scorer audits, blind probes, paired resolution, rerun stability, and provenance records.
- **Run from scripts safely**: missing choices exit with `NEEDS_TTY` and exact flags to add; long runs use `--detach`, then `--status --json`.

## First run (about 5 minutes)

1. Docker is running for `coding` and `data_analysis`, and no other llama-server is on the GPU.
2. Run a tiny end-to-end check with 2 questions, the smallest model, and no Docker:

   ```bash
   cd <evalkit-repo>
   .venv/bin/python -m evalkit.run --models gemma-e2b --categories fresh_puzzles --length 2 --yes
   ```

3. Open the `Report:` path it prints; it is also copied to the Desktop `Eval Lab/results` folder.

The first run of a category downloads its datasets from Hugging Face, which takes a few minutes for all 18. To prefetch ahead of time without the GPU:

```bash
.venv/bin/python -m evalkit.run --prefetch --categories all
```

Or type `/eval-lab` in Claude Code: menus for categories and models, a length menu with time estimates, and a background launch.

## Commands

```bash
.venv/bin/python -m evalkit.run              # asks: which models, which categories, how long (needs a terminal)
.venv/bin/python -m evalkit.run --models qwen35-9b,gemma-12b --categories coding --length quick --yes
.venv/bin/python -m evalkit.run --list       # models, categories, lengths (--list-json for scripts)
.venv/bin/python -m evalkit.run --estimate --models all --categories all    # JSON minutes per length
.venv/bin/python -m evalkit.run --report runs/<run id> [--publish]         # rebuild report + metrics
.venv/bin/python -m evalkit.parallel_probe --models qwen35-9b --dense 32 --moe 16 --kv q8_0
.venv/bin/python -m evalkit.run --version | --show-config | --prefetch --categories all

# long runs: start in the background, then watch and steer it
.venv/bin/python -m evalkit.run --models all --categories all --length quick --detach
.venv/bin/python -m evalkit.run --status            # models done, current model, ETA, warnings (--json too)
.venv/bin/python -m evalkit.run --skip qwen38-27b   # skip a queued model (read between models)
.venv/bin/python -m evalkit.run --finish            # stop after the current model; report written as usual
# --status, --skip and --finish act on the newest run; --run runs/<run id> picks another

# instrument checks (2.4)
.venv/bin/python -m evalkit.run --audit                          # every scorer: reference must pass, empty and wrong must fail; no GPU
.venv/bin/python -m evalkit.run --models qwen35-4b --categories all --length quick --blind --detach   # + blind probe
.venv/bin/python -m evalkit.run --compare runs/A,runs/B          # rerun stability of the models two runs share
```

Each run writes `runs/<run id>/`:

- `report.html`
- `metrics.html`
- `results.jsonl`, one row per question
- `items.jsonl`, full prompt, every reply, answer, target and grader reason per question; this is the report's Items index
- `run.json`, every setting, so runs can be compared
- Inspect JSON logs
- llama-server logs

The whole run holds memguard's lock, so it waits for and blocks other heavy GPU jobs. The runner refuses to start while any llama-server is running; stop the local coder first:

```bash
python <localcode-repo>/localcode.py --stop
```

`run.json` is written when the run starts and updated as each model starts and ends, with status, pid, current model, and git commit. `result.json` lands at the end with report and metrics paths, score and wall time per model, and skipped models.

**From scripts and agents:** pass every choice as a flag; use `--detach` for anything longer than a few minutes. It implies `--yes`, returns at once, and prints the log path. Then poll `--status --json`. Without a terminal, a missing choice exits with `NEEDS_TTY` and the exact flags to add, never a hung prompt. Add `--json` to get errors as one JSON object. The GPU check runs before any menu and the Docker check right after the categories, so nothing is refused at the end. To drop a model mid-run, use `--skip` / `--finish`: never kill processes to steer a run.

## Options

- **Models** (`--models`, or pick in the menu): Gemma 4 E2B, Qwen3.5 9B, Gemma 4 12B, Gemma 4 26B-A4B (MoE), Qwen3.5 35B-A3B (MoE), Qwen3.8 27B (dense; ~6 GB spills into RAM, much slower). One at a time. Default serving: llama-server, 4 slots x 4096 tokens, f16 cache, thinking off.
- **Categories** (one or several, or `all`): coding, math, chemistry, data_analysis, physics, biology, knowledge, instructions, reasoning, commonsense, reading, truthfulness, medicine, multilingual, fresh_puzzles, code_tracing, strategy_games, simulation_games.
- **Length** (items per category): quick 20, standard 50, full 100, or any number.
- **Reasoning**: `direct` (default; multiple choice answered with a letter only) or `cot` (each benchmark's own step-by-step prompt; several times the tokens).
- **Accelerants** (optional): `--accel` measures speculative-decoding helpers per model and keeps the fastest. `--parallel` serves many requests at once. `--kv q8_0` halves cache memory.
- **`--audit`**: scorer self-audit over the chosen categories at the chosen length, default all / quick; writes `runs/audit-<time>/audit.json`; exit 1 when any source has a defect. No GPU.
- **`--blind`**: after each model's normal tasks, rerun the multiple-choice items with the question hidden; reported separately, never in a score.
- **`--compare RUN1,RUN2[,...]`**: per-item flips and score spread of the models shared by the runs; warns when catalog versions differ.

## Many requests at once (`--parallel`, `--kv`)

One llama-server per model with N slots that share ONE cache pool (`--kv-unified`); each request is still capped at 4096 tokens, so answers are comparable with default runs. Syntax: `dense=N,moe=N` by model type, or per model `<key>=N:pool`, where pool is shared cache tokens.

Example:

```bash
.venv/bin/python -m evalkit.run --parallel dense=32,moe=16 --kv q8_0
```

Pick settings with `evalkit.parallel_probe` v2: it sends 72 real eval prompts, 4 per category, with 768-token answers, tries the slot cap and half of it at 16k/32k/64k pools, and accepts only CLEAN settings: no layers on the CPU, no cache-full events, no failed requests, every request >= 0.5 tok/s. The fastest clean setting that beats the 4-slot baseline by 5% wins; otherwise the model keeps 4 slots. It prints `SPEC: key=N:pool,...` (`key=4` = no parallel) for `--parallel`. During a run, `--status` warns when the current model has layers on the CPU or cache-full events.

Why v2 (`2026-11-19`): a private 4096-token cache per slot, `32 x 4096 = 131k`, pushed layers to the CPU and made runs 3x slower, so the default pool is 32k. Then v1's toy prompts picked a 16k pool for Gemma 4 12B that starved on real items: 789 cache-full events, 467 retries; its 32k fallback put one layer on the CPU and ran Gemma ~2x SLOWER than 4 slots, about 60 min vs 26. Real-run speed-ups that held: Qwen3.5 9B 1.6x, 609 s vs 976 s at 4 slots. v1's toy-prompt numbers in `runs/parallel-probe-20261119-2025` overstate every model; re-probe with v2 before trusting a setting.

## Errors

Every refusal prints `evalkit: <what failed, with the values> (<CODE>)` and a `fix:` line on stderr. With `--json`, it is one object with `code`, `detail`, `fix`, `exit`, and `recovery`. Exit codes are 2 usage, 3 environment not ready, and 4 missing file or run. All of these happen before any model is loaded, so the fix is always to change the command and rerun.

| Code | Exit | Meaning | Fix |
|---|---:|---|---|
| `UNKNOWN_CHOICE` | 2 | a model, category or length key that does not exist | keys from `--list` |
| `NEEDS_TTY` | 2 | a choice, or `--yes`, is missing and there is no terminal to ask in | pass it as a flag |
| `BAD_PARALLEL` | 2 | a `--parallel` entry is not `dense=N`, `moe=N` or `<key>=N[:pool]` | see the example in the message |
| `PUBLISH_NEEDS_REPORT` | 2 | `--publish` without `--report` | add `--report runs/<run id>` |
| `ESTIMATE_NEEDS_CHOICE` | 2 | `--estimate` without `--models` or `--categories` | add both |
| `PREFETCH_NEEDS_CATEGORIES` | 2 | `--prefetch` without `--categories` | add `--categories <keys>` or `all` |
| `GPU_BUSY` | 3 | a llama-server is already running | stop it, then rerun |
| `DOCKER_DOWN` | 3 | coding / data_analysis picked but Docker is not running | start Docker, or drop those categories |
| `MODEL_FILE_MISSING` | 4 | a model's GGUF file is not on disk | download it, set `EVALKIT_GGUF_DIR`, or leave it out |
| `NO_RUN` | 4 | `--report` / `--status` / `evalkit.metrics` folder has no `run.json` | pass a folder from `runs/` |
| `RUN_NOT_RUNNING` | 3 | `--skip` / `--finish` but the run is not running | check `--status`, or pass `--run <folder>` |
| `BAD_CONFIG` | 2 | `evalkit.toml` is not valid TOML or has an unknown key | fix the line, or move the file away |

## Configuration

Machine settings live in `evalkit/config.py`: each comes from an environment variable, else `evalkit.toml` in the lab folder, machine-local and gitignored; start from `evalkit.toml.example`; `EVALKIT_CONFIG` points elsewhere; else the default for this PC. `--show-config` prints every value and where it came from.

| Setting | Env variable | What |
|---|---|---|
| `llama_server` | `EVALKIT_LLAMA_SERVER` | llama-server |
| `cuda_lib` | `EVALKIT_CUDA_LIB` | the torch/lib folder llama-server needs on LD_LIBRARY_PATH |
| `memguard` | `EVALKIT_MEMGUARD` | spillsafe launcher (`~/.local/bin/memguard`) |
| `gguf_dir`, `hf_hub` | `EVALKIT_GGUF_DIR`, `EVALKIT_HF_HUB` | model folders |
| `results_dir` | `EVALKIT_RESULTS` | where reports are published |
| `port` | `EVALKIT_PORT` | llama-server port (`8093`) |
| `memguard_ram` | `EVALKIT_MEMGUARD_RAM` | GiB free RAM to wait for; default is the biggest model's budget |
| `default_pool` | `EVALKIT_DEFAULT_POOL` | shared cache for `--parallel` without a pool (`32768`) |
| `llama_server_master` | `EVALKIT_LLAMA_SERVER_MASTER` | llama.cpp master build: Inkling, Qwen3.5-4B |
| `llama_server_dory` | `EVALKIT_LLAMA_SERVER_DORY` | the brianchmielNV fork for Nemotron Dory's looped arch |
| `devices` | `EVALKIT_DEVICES` | llama-server `--device` for models that set none, e.g. `CUDA1` = the P40; default: all GPUs |

Pinned Python packages are in `requirements-lock.txt`. Each run records the evalkit version and git commit in `run.json`.

## Helper scripts and watchers

Prefer `--detach`, `--status`, `--skip`, and `--finish` to any script around a run. If you must write one (`2026-11-19`: a watcher that outlived a stop timed out, ran its kill step, and killed a later run):

- after a wait loop, re-check the trigger and exit if it is not met; a timeout never runs the action;
- target one run by its folder or `run.json` pid, never "every evalkit process";
- after stopping a background task, confirm with the process list (`ps` matched by command line) and kill leftovers with `kill`; a stopped wrapper can leave its script running.

## Troubleshooting

- **Stuck at `memguard: waiting for memory`**: another heavy job holds the lock, or free RAM is under budget + 6 GiB reserve. Close apps, or set `memguard_ram` lower; MoE models keep ~8 GB in RAM.
- **Is it still going?** `--status` shows the current model, datasets done, ETA, and warns about CPU layers and cache-full events. "stopped (its process is gone)" means it died: `--report <folder>` still renders what finished.
- **`HTTP retries` climbing in the log**: requests are failing and being retried. Look in `runs/<id>/server-<model>.log` for "failed to find a memory slot", meaning the shared pool is too small, or "exceeds the available context size", meaning one item is longer than 4096 tokens; it counts as wrong for every model.
- **Very slow model with many slots**: check the server log for "assigned to device CPU"; the cache pushed layers off the GPU, so lower the pool.
- **A delegate model holds the 3060**, e.g. Strata serving Flash Next: start the run with `EVALKIT_DEVICES=CUDA1 EVALKIT_MEMGUARD_RAM=1` so models load on the P40 and memguard's RAM check, free RAM − 6 GiB reserve, does not wait forever while the delegate holds RAM.
- **Inspect's `Control server failed to start` and empty-metric `ZeroDivisionError` / `StatisticsError` warnings**: harmless, and filtered out of the log since 2.2; `EVALKIT_SHOW_ALL_WARNINGS=1` shows them again.

## Categories and sources

| Category | Sources (Inspect Evals) | Scored by |
|---|---|---|
| Coding | HumanEval, MBPP sanitized | running the code in Docker (no network) |
| Math | GSM8K, MATH (levels 1-5) | exact number / sympy equivalence |
| Chemistry | MMLU-Pro chemistry, GPQA Diamond chemistry, ChemBench | answer letter / ChemBench's scorer |
| Data analysis | DS-1000 pandas + NumPy | running the code in Docker (no network) |
| Physics, Biology | MMLU-Pro + GPQA Diamond | answer letter |
| General knowledge | MMLU-Pro law, history, economics, business, psychology, philosophy, health | answer letter |
| Instruction following | IFEval | rule checks (prompt-level strict) |
| Logic & reasoning | BIG-Bench Hard (27 tasks), MuSR murder mysteries, ARC-Challenge | exact match / answer letter |
| Commonsense | HellaSwag, WinoGrande, PIQA, CommonsenseQA | answer letter |
| Reading comprehension | RACE-H, BoolQ | answer letter / yes-no |
| Truthfulness & bias | TruthfulQA mc1, BBQ (stratified over 11 bias categories) | answer letter |
| Medicine | MedQA, PubMedQA | answer letter |
| Multilingual math | MGSM (10 languages) | exact number |
| Fresh puzzles | **generated by `fresh.py`** (dates, clocks, arithmetic, strings, lists, seating logic) | exact answer |
| Code tracing | **generated by `fresh.py`** (7 program templates; key = the program's real output) | exact output |
| Strategy games | **generated by `games.py`**: maze shortest route (BFS), tic-tac-toe winning square, Nim (any winning move, verified), Connect Four winning column | exact answer / Nim verifier |
| Simulation games | **generated by `games.py`**: grid robot after a command string, a 2048 swipe, text-adventure inventory | exact answer |

The two generated categories cannot be in any model's training data, so they are the contamination check: a model that scores well on public benchmarks but drops more than its peers on fresh items is suspect. New multiple-choice sources keep the benchmark's own letter-only prompt, wrapped by `mc_letter` for the retry; the original eight keep the generic prompt so their scores stay comparable with the first runs.

## Token-efficiency rules

- Letter-only multiple choice unless `--reasoning cot`: up to 256 tokens for the first reply, compliant models answer `ANSWER: X` in ~4, then one 12-token "letter only" retry if no answer line came back. A hard 32-token cap scored small models 0% on calculation questions: they start working the problem and get cut off before answering.
- One attempt per item; some tasks default to 4-5 epochs for pass@k.
- No few-shot examples; thinking off on the server.
- No grader model anywhere: code runs in a sandbox, math is matched exactly. The `math` task's default scorer would ask the model under test to grade itself, so it is dropped.
- Fixed items: sorted ids + seed 20261119, stratified by subject/level/subset, identical for every model, so the report can compare models question by question with McNemar.
- Small samples are noisy: with 20 items a category's 95% interval is about ±20 points. The report shows the intervals; use `standard` or `full` before trusting a gap between two models.

## Catalog versions

Each category has a version in `CATEGORY_VERSION` in `catalog.py`; runs record it, and reports should only compare runs of the same version. v2 (`2026-11-19`) added harder or broader sources after run `20261119-1251-quick` showed 9 of 16 categories saturated: APPS + BigCodeBench, MATH levels 3-5 + AIME 2024-26, SciKnowEval multiple choice for chemistry and physics, DS-1000 SciPy, LAB-Bench SeqQA/ProtocolQA, MMLU-Pro CS/engineering/other + AGIEval LSAT, IFEvalCode (Python), BIG-Bench Extra Hard, WorldSense, DROP, MMLU clinical, MMMLU (10 languages), a generated honesty set of real facts vs invented ones, and harder generated puzzles and programs. `--catalog v1` reproduces the original items exactly.

## Metrics (`eval lab`)

```bash
.venv/bin/python -m evalkit.metrics runs/<run id>
```

Writes `metrics.json`, `metrics.html`, and `metrics/audit-<run>.jsonl`. Definitions and decision rules were preregistered before the first 6-model run in `metrics/PREREG-2026-11-19.md`:

- **M1 calibration** from the answer letter's probability, top-10 logprobs: ECE, Brier, AUROC, over-confidence.
- **M2 fresh vs public relative gap**.
- **M3 answer-format compliance**, retry rate.
- **M4 benchmark health**: items solved by all / none; the "none" list feeds the grader audit.
- **M5 shared errors**, phi matrix.
- **M6 cost per correct answer**.
- **M7 BBQ ambiguous vs disambiguated**.

95% intervals come from a cluster bootstrap over sources, fresh by generator type, stratified public / fresh.

## Instrument checks (2.4)

The ai-evals research library's main finding: check the measuring instrument before trusting the measurement. These probes verify the harness itself, not the model.

- **Logprob probe**: at the start of every model, 8 identical multiple-choice requests at the run's own number of slots, scored the way the run scores letters; the answers must agree, the letter confidence must not spread by more than 0.02, and every generated token must carry a logprob record. Result is in `run.json` (`lp_probe`), a line in the log, and the report's Instrument checks table.
- **Scorer audit** (`--audit`): every source's real scorer gets three crafted replies per item without a model: the reference, which must pass, an empty reply, and a wrong answer, which must fail. No GPU.
- **Blind probe** (`--blind`): the multiple-choice items again with the question hidden; a source whose blind accuracy's 95% interval sits above chance can be answered from the options alone. Items every model got right blind are listed.
- **Paired resolution**: the Model vs model table adds Holm p, Holm-Bonferroni over all pairs, a 95% CI of the accuracy gap from a paired bootstrap that resamples sources, Items to resolve for McNemar at 80% power, and a verdict: resolved only when Holm p < 0.05 and the CI excludes 0, otherwise unresolved. With few sources the CI is wide; read "unresolved" as "not shown", not "equal".
- **Brier skill** on the metrics page, M1: `1 − Brier / the Brier of always answering with the model's own accuracy`; above 0, the letter confidence separates right from wrong better than a flat guess.
- **Error kinds**: every errored row says whose failure it was: server, sandbox, grader or other, in the Errors table's "By kind" column. Errored rows stay out of every score.
- **Provenance**: `run.json` records each model's GGUF sha256, cached in `~/.cache/evalkit/sha256.json`, the llama-server build, the GPUs and driver, and the server's `/props`, including chat template sha256.
- **Rerun stability** (`--compare`): per model, accuracy in each run over the items scored in all of them, the spread in points, and the items that flipped.

## Report

Accuracy by category is one card per category: a bar per model with its Wilson 95% interval, best score in bold, errored items noted, and the category's sources in a fold-out. The report also includes overall accuracy, output tokens per correct answer, throughput, per-source table, model-vs-model table, and errors for categories that had any. Tables scroll in place; the page works at phone width. It is self-contained HTML with no network, light and dark themes.

Series colours come from Sanzo Wada's *A Dictionary of Color Combinations*: `evalkit/palette.py` searches his combinations, and chains of two that share a colour, for the subset and order that passes the data-viz checks: lightness band, chroma, colour-blind separation, contrast, separately for light and dark. A 6th model keeps the first five slots and adds one Wada colour via `palette.extend`: no 6-colour Wada set clears every pairwise floor in the dark band, so the pick maximises the worst normal-vision distance to all slots. Light: Green `#489b6e`; dark: Khaki `#bc892b`; both pass the validator.

## Files

- `parallel_probe.py`: pool probe for `--parallel`
- `accel.py`: speculative-decoding probe
- `games.py`: generated games
- `fresh.py`: generated categories
- `metrics.py`: eval-lab metrics
- `catalog.py`: categories and item selection
- `models.py`: model registry and server settings
- `run.py`: menu + runner
- `report.py`: HTML report, written by the local Qwen3.5-35B-A3B coder from `specs/report_spec.md`, checked by `specs/test_report.py`
- `palette.py` + `data/`: Wada palette rule
- `vendor/validate_palette.py`: data-viz validator
