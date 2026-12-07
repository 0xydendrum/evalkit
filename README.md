# evalkit

[![Version](https://img.shields.io/badge/version-v2.4.0-blue)](CHANGELOG.md)
[![Categories](https://img.shields.io/badge/categories-18_evaluation_categories-green)](evalkit/README.md)
[![Stack](https://img.shields.io/badge/stack-Inspect_AI_%2B_llama.cpp-orange)](#quick-start)
[![Self-Audited](https://img.shields.io/badge/self--audited-instrument_checks_built--in-purple)](#instrument-self-verification-v24)

**evalkit** is an automated, self-verifying local LLM evaluation harness that orchestrates `llama-server` (`llama.cpp`) lifecycles and `Inspect AI` task execution across **18 benchmark categories** (including Docker-sandboxed `coding` and `data_analysis`). It scores model responses, computes statistical metrics, and generates self-contained interactive HTML reports (`report.html`) alongside a statistical metrics dossier (`metrics.html`).

Standard local leaderboards often silently mislead: broken regex/exact-match scorers, unresolved pairwise noise, MCQ option-only shortcuts, and streaming logprob drift can inflate or deflate scores without warning. **evalkit 2.4** builds six instrument-integrity checks directly into the harness (validated on a 1,981-question study; see [ROADMAP-2.4.md](ROADMAP-2.4.md)) so you can trust the measurement before trusting the model.

Built by [0xydendrum](https://github.com/0xydendrum): designed, directed, and verified by hand; AI coding agents (Claude models and a local Qwen model) wrote most of the code. Paths in configuration examples are placeholders for your machine.

## Instrument Self-Verification (v2.4)

The ai-evals research library's main finding: check the measuring instrument before trusting the measurement. These probes verify the harness itself, not the model:

1. **Deterministic Scorer Self-Audit (`--audit`)** — Every source's real scorer gets three crafted replies per item without a GPU: the reference must pass, an empty reply and a wrong answer must fail. First run found 4 of 54 sources defective; after fixes, 0 defects remain.
2. **Paired Statistical Resolution (`stats.py`)** — The Model vs model table adds Holm p (Holm-Bonferroni over all pairs), a 95% CI of the accuracy gap (paired bootstrap resampling sources), Items to resolve (McNemar paired sample size at 80% power), and a verdict: resolved only when Holm p < 0.05 and the CI excludes 0.
3. **Hidden-Question Option-Only Shortcut Probe (`--blind`)** — Multiple-choice items are rerun with the question hidden; a source whose blind accuracy's 95% interval sits above chance can be answered from options alone. Blind rows never enter a score.
4. **Server Logprob Integrity Probe (`lpcheck.py`)** — At the start of every model, 8 identical multiple-choice requests at the run's own slot count are scored through `letter_confidence`; flags disagreeing answers, letter-confidence spread over 0.02, and generated tokens without a logprob record.
5. **Cross-Run Rerun Stability (`--compare runs/A,runs/B`)** — Per model, accuracy per run over items scored in all runs, the spread in points, flipped items, and a warning when catalog versions differ.
6. **Typed Error Attribution & Provenance** — Every errored row records `error_kind` (server / sandbox / grader / other); `run.json` records each model's GGUF sha256, llama-server build, GPUs/driver, and `/props` chat template sha256.

## Quick Start

From the repository root:

```bash
# 5-minute end-to-end verification (2 questions, smallest model, no Docker):
.venv/bin/python -m evalkit.run --models gemma-e2b --categories fresh_puzzles --length 2 --yes

# Prefetch all datasets ahead of time (no GPU needed):
.venv/bin/python -m evalkit.run --prefetch --categories all
```

Open the `Report:` path printed by the run (also copied to the Desktop `Eval Lab/results` folder).

## Core CLI Workflow

```bash
# Interactive menu (needs a terminal):
.venv/bin/python -m evalkit.run

# Non-interactive evaluation:
.venv/bin/python -m evalkit.run --models qwen35-9b,gemma-12b --categories coding --length quick --yes

# List models, categories, lengths (--list-json for scripts):
.venv/bin/python -m evalkit.run --list

# Estimate minutes per length:
.venv/bin/python -m evalkit.run --estimate --models all --categories all

# Parallel probe (slot cap + pool selection):
.venv/bin/python -m evalkit.parallel_probe --models qwen35-9b --dense 32 --moe 16 --kv q8_0

# Background run steering:
.venv/bin/python -m evalkit.run --models all --categories all --length quick --detach
.venv/bin/python -m evalkit.run --status            # models done, current model, ETA, warnings (--json too)
.venv/bin/python -m evalkit.run --skip qwen38-27b   # skip a queued model (read between models)
.venv/bin/python -m evalkit.run --finish            # stop after the current model; report written as usual

# Instrument checks (2.4):
.venv/bin/python -m evalkit.run --audit                          # scorer self-audit; no GPU
.venv/bin/python -m evalkit.run --models qwen35-4b --categories all --length quick --blind --detach   # + blind probe
.venv/bin/python -m evalkit.run --compare runs/A,runs/B          # rerun stability

# Rebuild report + metrics:
.venv/bin/python -m evalkit.run --report runs/<run_id> [--publish]
```

**Publish gate rule:** raw `.eval` archives are never published. `--publish` requires `--report runs/<run id>`.

## Output Artifacts & Interactive Reports

Each run writes to `runs/<run id>/`:

- `report.html` — Self-contained HTML report (no network), light and dark themes, phone-width friendly.
- `metrics.html` — Statistical metrics dossier (M1–M7).
- `results.jsonl` — One row per question.
- `items.jsonl` — Full prompt, every reply, answer, target, and grader reason per question (the report's Items index).
- `run.json` — Every setting, updated as each model starts and ends (status, pid, current model, git commit); `result.json` lands at the end.

## Repository Documentation Map

| Document | Purpose |
|---|---|
| [evalkit/README.md](evalkit/README.md) | Full operator manual, commands, errors, troubleshooting |
| [REPORT-RULEBOOK.md](REPORT-RULEBOOK.md) | HTML report layout, Chart.js & Wada accessible color specification |
| [DX-NOTES.md](DX-NOTES.md) | CLI & agent DX specification |
| [ROADMAP-2.4.md](ROADMAP-2.4.md) | The 15 build loops and live-run findings |
| [metrics/PREREG-2026-11-19.md](metrics/PREREG-2026-11-19.md) | Preregistered metric definitions and decision rules |
| [metrics/AUDIT-2026-11-19.md](metrics/AUDIT-2026-11-19.md) | Metrics audit notes |
| [CHANGELOG.md](CHANGELOG.md) | Version history and serving changes |
| [evalkit.toml.example](evalkit.toml.example) | Machine-local configuration template |
| [requirements-lock.txt](requirements-lock.txt) | Pinned Python packages |
