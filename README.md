# evalkit 2.4.0: a local LLM benchmark harness that checks its own instrument

evalkit runs 18 categories of benchmark questions against local models (llama.cpp servers, Inspect AI), scores them and
writes an HTML report plus a metrics page. Version 2.4 adds checks on the measuring instrument itself: a grader audit
(every scorer gets a correct answer, an empty reply and a wrong answer), paired model-vs-model statistics that say when
a comparison is settled, and a hidden-question probe for multiple-choice shortcuts. Results of the 1,981-question run:
[ROADMAP-2.4.md](ROADMAP-2.4.md). Changes: [CHANGELOG.md](CHANGELOG.md).

Built by [0xydendrum](https://github.com/0xydendrum): I designed, directed and verified it; AI coding agents (Claude
models and a local Qwen model) wrote most of the code. Paths in the config example are placeholders for your machine.

## eval-lab (setup notes)

> **Running benchmarks? Start at [evalkit/README.md](evalkit/README.md)** (first run, commands, errors, troubleshooting),
> or type `/eval-lab` in Claude Code. evalkit starts and stops its own llama-server per model; the hand-started server
> below is the original T1 smoke-test setup, not needed for evalkit. How to make evalkit better: [DX-NOTES.md](DX-NOTES.md).

Local evaluation lab from a 2026-11-18 design doc (private). Task T1 status below.

## Installed (2026-11-18)
- Docker (native, `sudo systemctl start docker`).
- Python venv `.venv` (Python 3.12.10) with inspect_ai 0.3.291 and openai 3.55.1.
- llama-server API key in `.secrets/llama_api_key` (only the user's account can read it; never commit).

## Model server
`.\start_server.ps1` — Gemma 4 26B-A4B on 127.0.0.1:8091 with `--alias local --jinja --api-key-file .secrets\llama_api_key -np 4 -c 65536 -ngl 99 --n-cpu-moe 18`
(the Unsloth llama-server build needs torch\lib on PATH, or it silently runs on CPU; the script sets it).

## Smoke tests
- `.\run_smoke.ps1 smoke_model.py` — Inspect -> llama-server with native tool calling. PASSED 2026-11-18 (add(17, 25) called, accuracy 1.0).
- `.\run_smoke.ps1 smoke_docker.py` — bash tool inside the Docker sandbox (compose.yaml, network_mode none), scored by reading the file in the container. PASSED 2026-11-18 (Docker 29.9.3: model ran `echo 42 > /workspace/answer.txt`, scorer read 42 back in the container, accuracy 1.0; a `--network none` container gets "Network is unreachable"). Needs Docker Desktop running.
- Harmless on Linux: Inspect warns "Control server failed to start ... no attribute 'AF_UNIX'"; evals still run.

T1 is done.

Logs are written as JSON to `logs/` (publish gate rule: never publish `.eval` archives).
