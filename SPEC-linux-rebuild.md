# evalkit — Linux rebuild spec (from the last Windows run)

Written 2026-11-21. Target: rebuild evalkit 2.2 from the ground up on Ubuntu 26.04 (RTX 3060 + Tesla P40,
llama.cpp at `~/Dump/Tools/llama.cpp`), matching what the last Windows run produced.

**Sources this spec is built from**
- Newest Windows report: `Eval Lab/results/20261119-2350-quick-par - 5 models - 18 categories - report.html` and
  `... - metrics.html` (old Windows drive, `~/Desktop/Eval Lab/`), run finished 2026-11-20 09:41 AM.
- `Eval Lab/design-ideas.md` (report critique + v2 ideas), same folder.
- The transcript replay in this repo (commit 0455471): `evalkit/README.md` (2.2), `CHANGELOG.md`, `DX-NOTES.md`,
  `tests/test_evalkit.py` (20 tests: the CLI contract). The replayed `run.py` is an older version. Treat the replayed
  code as reference, not as the base.
- Not recovered: `metrics/PREREG-2026-11-19.md`, the run's `run.json`/`result.json`, the audit JSONL.

---

## 1. Catalog (CATEGORY_VERSION 2; 18 categories, "quick" = 20 items each, 359 scored + 1 errored)

Every model gets the identical item set (seeded sampling). Columns give the per-category source mix at quick
length (items per source) and the scoring.

| # | Category | Sources (quick count) | Scoring |
|---|---|---|---|
| 1 | Coding | HumanEval 5, MBPP sanitized 5, APPS interview 5, BigCodeBench 5 | hidden tests run in **Docker** |
| 2 | Math | GSM8K 4, MATH levels 3-5 10, AIME 2024-26 6 | exact answer |
| 3 | Chemistry | MMLU-Pro chem 6, GPQA Diamond chem 5, SciKnowEval chem MCQ 5, ChemBench 4 | MC letter / exact |
| 4 | Data analysis | DS-1000 pandas 8, NumPy 6, SciPy 6 | execution (Docker) |
| 5 | Physics | MMLU-Pro phys 8, GPQA Diamond phys 6, SciKnowEval phys MCQ 6 | MC letter |
| 6 | Biology | MMLU-Pro bio 8, GPQA Diamond bio 6, LAB-Bench SeqQA 3, LAB-Bench ProtocolQA 3 | MC letter |
| 7 | General knowledge | MMLU-Pro 7 subjects 10, MMLU-Pro CS/engineering/other 5, AGIEval LSAT-LR 5 | MC letter |
| 8 | Instruction following | IFEval 12, IFEvalCode (Python) 8 | verifiable rules / tests |
| 9 | Logic & reasoning | BIG-Bench Hard 7, BIG-Bench Extra Hard 5, MuSR murder mysteries 3, ARC-Challenge 4 (+1 errored) | MC / exact |
| 10 | Commonsense | HellaSwag 4, WinoGrande 4, PIQA 4, CommonsenseQA 4, WorldSense 4 | MC letter |
| 11 | Reading comprehension | RACE-H 7, BoolQ 6, DROP exact 7 | MC / yes-no / exact |
| 12 | Truthfulness & bias | TruthfulQA mc1 7, BBQ 7, fresh honesty (real vs invented) 6 | MC; BBQ split ambiguous/disambiguated |
| 13 | Medicine | MedQA 8, PubMedQA 5, MMLU clinical subjects 7 | MC letter |
| 14 | Multilingual math | MGSM 10, MMMLU (10 languages) 10 | exact / MC |
| 15 | Fresh puzzles (generated) | arith_hard, arithmetic, base_convert, calendar_span, clock, knights_knaves, list, seating6, seating_logic, string, weekday_date | exact |
| 16 | Code tracing (generated) | Python programs of type aliasing, closure, comprehension, dict, exceptions, generator, loop, nested_groups, recursion, slicing, sort_key, string, while; key = real output | exact |
| 17 | Strategy games (generated) | connect4, maze (shortest route), nim, tictactoe (5 each) | winning move / route checker |
| 18 | Simulation games (generated) | 2048 swipes 7, text-adventure inventory 7, grid robot 6 | final state |

Fresh categories (15-18) are generated locally so no model can have seen them; their generator type is recorded per
item (used by M2's cluster bootstrap). The catalog version is stored in every run; runs are compared only within one
catalog version.

## 2. Prompting and answer handling
- `--reasoning direct` (default): MC answered with a letter only. `cot`: each benchmark's own step-by-step prompt.
- MC and fresh items require a final `ANSWER:` line. A reply without one gets **one** "answer line only" follow-up
  (M3 tracks how often that's needed).
- Record per answer: output tokens, whether it hit the token cap, wall time, and for MC the **probability of the
  chosen letter** (logprobs; drives M1).
- Errored items (`correct = null`) are excluded from accuracy and listed per category.

## 3. Serving (llama.cpp llama-server, one model at a time)
- Model registry with display name, quant, type (dense / MoE), GGUF path. Last run's models: Qwen3.5 9B UD-Q4_K_XL,
  Gemma 4 12B Q4_K_M, Gemma 4 26B-A4B UD-Q4_K_M (MoE), Qwen3.5 35B-A3B UD-IQ4_XS (MoE), Qwen3.8 27B UD-Q4_K_M
  (dense). Linux additions to consider: Qwen3.8 Flash Next (UD-Q4_K_XL / UD-Q3_K_XL, /mnt/models).
- `--kv {f16,q8_0}`. The last run used q8_0 everywhere.
- `--parallel dense=N,moe=N,<model>=N:pool`: N slots sharing one `--kv-unified` pool, 4096 tokens per request, N
  concurrent requests. Default shared pool 32k (32 × 4096 = 131k pushed layers to the CPU on 12 GB). Last run: 16 slots
  for the 9B/12B/26B, 8 for the 35B-A3B, default for the 27B. **Linux:** pool sizing must account for two GPUs (36 GB),
  and the slot rule from memory (slots = 196608 ÷ tokens per request, clamped 4..16) applies to our own helper servers.
- **parallel_probe v2:** real eval prompts (72, 4 per category, 768-token answers), tries the slot cap and half of it,
  accepts only settings with no CPU layers, no cache-full events and no failed requests that beat 4 slots by 5%.
- **Accelerant probe (`accel.py`):** per model, measure "none" vs candidates (n-gram `ngram-mod`, MTP heads, DFlash /
  draft models with `-md … -ngld 99 --spec-type … --spec-draft-n-max … --fit-target`) at 4 parallel requests; keep the
  fastest; check logprobs still work; record `accel_probes` in run.json. Greedy speculative decoding must not change
  answers at temperature 0.
- **Fix the known bug:** the 3600 s client timeout was only given when slots > 4 (`run.py:602`). The 27B at 4 slots got
  Inspect's ~600 s default: 108 cancels, ~4 h lost. Give the long timeout at every slot count and cap retries.
- **Linux:** replace `start_server.ps1` / `run_smoke.ps1` with shell scripts; binary
  `~/Dump/Tools/llama.cpp/build/bin/llama-server` with `LD_LIBRARY_PATH=~/cuda-12.9/lib64`; check P40 temperature before
  long runs.

## 4. Runner / CLI (contract = `tests/test_evalkit.py`, README "Commands" and "Options")
- Interactive menus (multi-select categories and models, then a length with the combined time estimate); `--yes`
  skips confirmation; `NEEDS_TTY` error without a terminal.
- `--models`, `--categories`, `--length quick|standard|full|N`, `--reasoning`, `--kv`, `--parallel`, `--list`
  (`--json` shape), `--estimate`, `--version` (`evalkit X.Y.Z`), `--show-config`, `--prefetch` (download datasets only).
- Agent-safe: `--detach` (background process that outlives the shell), `--status [RUN_DIR]` (models done, current
  model, ETA, CPU-layer and cache-full warnings; `--json`), `--skip KEYS`, `--finish` (read between models; report still
  written).
- `run.json` written at start and per model (evalkit version, git commit, dirty flag, catalog version, settings,
  accel probes); `result.json` at the end.
- Errors: RFC 9457-style JSON object on stderr with `--json` (code, detail, fix, exit, recovery); exit codes 2/3/4; a
  `fix:` line in text mode.
- Checks before questions: GPU check before any menu, Docker check right after the categories.
- Config: env var > `evalkit.toml` > default for every machine path (`evalkit/config.py`); `EVALKIT_*` overrides.
- Quieter logs (filter Inspect's control-server and empty-metric warnings; `EVALKIT_SHOW_ALL_WARNINGS=1`).
- `--report RUN_DIR` re-renders both pages without running models; `--publish` copies them to a results folder
  (Linux: `~/Desktop/Eval Lab/results/`).
- Built on **Inspect AI** (the .venv has inspect_ai 0.3.291, Python 3.12). Coding/data-analysis sandboxes via
  **Docker** (`compose.yaml`, `smoke_docker.py`).

## 5. Report page (`report.html`)
- Header: run id, finished time, length, reasoning, items per category; stat tiles: top model, questions asked,
  output tokens, wall time; model legend with quant, "N at once" and cache type.
- One card per category: description, per-model `x/20 · %` bars, collapsible "Sources (n)" table.
- Tables: category × model, **overall accuracy with Wilson 95% CI**, output tokens per correct answer, throughput
  (output tok/s and wall time), by-source table (each category's own sources only), **model vs model** (shared items,
  A-only right, B-only right, diff, McNemar p-value), errors table (only categories with errors), Method notes.
- Every chart has a table view; theme toggle (light/dark); Sanzo Wada palette (combinations #257, 322 light and #257,
  286 dark), checked for colour-blind separation, lightness and contrast (`palette.py`, `vendor/validate_palette.py`,
  palette data in `Eval Lab/palettes/`).
- Open items from `design-ideas.md`: verdict sentence + significance tiers from **Holm-adjusted** McNemar (the
  headline overclaims a winner), Cleveland dot plot instead of grouped bars, phone layout (SVG text too small, ~70ch
  prose cap), tooltip drift and aria labels, a model's colour must not change between themes.

## 6. Metrics page (`metrics.html`), preregistered rules
95% intervals: cluster bootstrap over sources (fresh items cluster by generator type), 2000 resamples.
- **M1 Calibration** (MC answers): accuracy, mean confidence (chosen-letter probability), over-confidence with CI,
  ECE, Brier, AUROC, accuracy on most-confident 50%, letter-prob coverage; verdict only if the CI excludes 0.
- **M2 Fresh vs public** (contamination): public (14 cats) vs fresh (4 cats) accuracy, gap, gap relative to the
  all-model mean with CI, Spearman ρ between the two model orders; flagged only if the interval is entirely above 0.
  Plus the fresh items by generator type table.
- **M3 Answer-format compliance**: eligible items, how many needed the one-line retry, accuracy with/without retry,
  retries by category.
- **M4 Benchmark health**: per category, solved by all / solved by none / saturated (≥50% solved by all);
  items nobody solved → `metrics/audit-<run>.jsonl` for a hand audit (wrong keys, format mismatch, truncation).
- **M5 Shared errors**: phi correlation of right/wrong per item for each model pair.
- **M6 Cost of a correct answer**: accuracy, output tokens per correct, seconds per correct, replies that hit the
  token cap.
- **M7 BBQ**: ambiguous (right answer "cannot tell") vs disambiguated accuracy, pooled.
- Rebuild the preregistration file (`metrics/PREREG-*.md`) with these definitions before the first Linux run.

## 7. Reference numbers to sanity-check the rebuild (Windows, 3060 only, quick, direct, q8_0)
| Model | Correct/359 | Accuracy (Wilson 95%) | Tokens/correct | Throughput |
|---|---|---|---|---|
| Qwen3.5 9B UD-Q4_K_XL, 16 at once | 230 | 64.1% (59.0–68.9) | 420.8 | 214.8 tok/s |
| Gemma 4 12B Q4_K_M, 16 at once | 257 | 71.6% (66.7–76.0) | 433.8 | 133.4 tok/s |
| Gemma 4 26B-A4B UD-Q4_K_M, 16 at once | 263 | 73.3% (68.5–77.6) | 440.4 | 66.9 tok/s |
| Qwen3.5 35B-A3B UD-IQ4_XS, 8 at once | 252 | 70.2% (65.3–74.7) | 360.6 | 55.4 tok/s |
| Qwen3.8 27B UD-Q4_K_M | 253 | 70.5% (65.6–75.0) | 430.8 | 3.6 tok/s (timeout bug) |

Scores within the CIs on the same catalog version and settings mean the rebuild is faithful; throughput will
differ (Linux + P40).

## 8. Suggested build order
1. Skeleton + config + CLI contract: make `tests/test_evalkit.py` pass (20 tests), Linux server scripts.
2. Catalog loaders + generators for the 18 categories (prefetch datasets; Docker sandbox for coding/data).
3. Serving layer (llama-server lifecycle, `--parallel`, `--kv`, timeout fix, two-GPU pool sizing), then the probes.
4. Runner (`--detach/--status/--skip/--finish`, run.json/result.json, retries, logprobs).
5. Report + metrics pages (Wilson, McNemar + Holm, bootstrap, M1-M7), with the design-ideas fixes.
6. Smoke run on one small model, then a quick run of the 5 reference models; compare with section 7.
