"""evalkit: benchmark local models by category and get an HTML report with charts.

  .venv/bin/python -m evalkit.run                      # interactive: pick models, categories, length
  .venv/bin/python -m evalkit.run --models all --categories coding,math --length quick --yes
  .venv/bin/python -m evalkit.run --list               # show models, categories, lengths
  .venv/bin/python -m evalkit.run --audit              # check every scorer (no model, no GPU); exit 1 = defects
Output: runs/<run id>/ with results.jsonl, items.jsonl (full text), run.json, Inspect JSON logs, server logs and report.html.
The whole run holds memguard's lock (one heavy GPU job at a time); it re-launches itself under memguard.
"""
import argparse
import json
import os
import subprocess
import sys
import re
import time
import urllib.request
from pathlib import Path

from . import __version__, catalog, config, lpcheck, models, palette, provenance

LAB = Path(__file__).resolve().parents[1]
RUNS = LAB / "runs"
# machine paths: environment variable > evalkit.toml > default (evalkit/config.py, README "Configuration")
CUDA = config.get("cuda_lib")
MEMGUARD = Path(config.get("memguard"))
PORT = config.get("port")


def code_version():
    """evalkit version plus the git commit and whether the tree had uncommitted changes, for run.json."""
    out = {"evalkit": __version__}
    try:
        rev = subprocess.run(["git", "-C", str(LAB), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        if rev.returncode == 0:
            dirty = subprocess.run(["git", "-C", str(LAB), "status", "--porcelain", "-uno", "--", "evalkit"],
                                   capture_output=True, text=True).stdout.strip()
            out.update(git=rev.stdout.strip(), dirty=bool(dirty))
    except OSError:
        pass
    return out

# Exit codes (README "Errors"): 2 usage (argparse uses 2 too), 3 environment not ready, 4 missing file or run.
EXIT_USAGE, EXIT_ENV, EXIT_MISSING = 2, 3, 4


JSON_ERRORS = False                             # --json: errors as one JSON object (RFC 9457-style) on stderr


def fail(code, what, fix, exit_code=EXIT_USAGE):
    """Print one agent-ready error to stderr and exit: what failed (with the values), a stable code that the README
    "Errors" table explains, and the exact fix on the last line. Rejected before any work, so nothing to undo."""
    if JSON_ERRORS:
        print(json.dumps({"type": f"evalkit:{code}", "code": code, "detail": what, "fix": fix, "exit": exit_code,
                          "recovery": {"action": "fix_and_retry", "side_effects": "none"},
                          "docs": "evalkit/README.md#errors"}), file=sys.stderr)
    else:
        print(f"evalkit: {what} ({code})\n  fix: {fix}", file=sys.stderr)
    sys.exit(exit_code)


def need_terminal(missing):
    """Menus and the Start prompt read stdin; without a terminal they would crash with EOFError (DX audit 2026-11-19).
    isatty() alone is not enough: on Windows a stdin redirected from NUL reports a terminal, so ask() also maps
    EOFError to this same error."""
    if missing and not has_terminal():
        _no_terminal(missing)


def has_terminal():
    """A real interactive console on stdin."""
    return sys.stdin is not None and sys.stdin.isatty()


def _no_terminal(missing):
    fail("NEEDS_TTY", f"{', '.join(missing)} not given and there is no terminal to ask in",
         "pass every choice as a flag, e.g. --models qwen35-9b --categories all --length quick --yes "
         "(keys: python -m evalkit.run --list)")


def ask(prompt, missing):
    try:
        return input(prompt)
    except EOFError:
        print(file=sys.stderr)                  # end the half-written prompt line before the error
        _no_terminal(missing)
# rough seconds per item at 40 tokens/sec with 4 in flight, by source kind (for the estimate only)
SECS = {"mc": 0.6, "code": 4.0, "math": 5.0, "chembench": 1.5, "ifeval": 4.0}


def kind(src):
    if src.mc:
        return "mc"
    if src.sandbox:
        return "code"
    return {"gsm8k": "math", "math": "math", "chembench": "chembench", "ifeval": "ifeval", "bbh": "chembench", "apps": "code", "bigcodebench": "code", "aime": "math",
            "boolq": "mc", "mgsm": "math", "fresh_puzzles": "chembench", "code_tracing": "chembench"}.get(src.key, "math")


def estimate_min(model_keys, cats, n):
    total = 0.0
    for mk in model_keys:
        speed = models.BY_KEY[mk].measured_tps or 40
        load = 60 if models.BY_KEY[mk].ram_gb > 8 else 20
        items = sum(q * SECS[kind(s)] for c in cats for s, q in zip(catalog.CATEGORIES[c].sources,
                                                                    catalog.quotas(catalog.CATEGORIES[c], n)))
        total += load + items * 40 / speed
    return total / 60


def ask_list(title, options, allow_all=True, missing=("a choice",)):
    print(f"\n{title}")
    for i, (key, text) in enumerate(options, 1):
        print(f"  {i}. {text}")
    hint = "numbers separated by commas" + (", or 'all'" if allow_all else "")
    while True:
        raw = ask(f"Choose ({hint}): ", list(missing)).strip().lower()
        if allow_all and raw in ("all", "a", "*"):
            return [k for k, _ in options]
        try:
            idx = [int(x) for x in raw.replace(" ", "").split(",") if x]
            if idx and all(1 <= i <= len(options) for i in idx):
                return [options[i - 1][0] for i in dict.fromkeys(idx)]
        except ValueError:
            pass
        print("  not understood, try again")


def ask_one(title, options, missing=("a choice",)):
    return ask_list(title, options, allow_all=False, missing=missing)[0]


def show_list():
    print("Models:")
    for m in models.on_disk():
        print(f"  {m.key:<16} {m.label}  (~{m.measured_tps:g} tokens/sec single chat)")
    hidden = [m.key for m in models.MODELS if not m.available]
    if hidden:
        print("  not on disk (hidden): " + ", ".join(hidden))
    print("Categories:")
    for c in catalog.CATEGORIES.values():
        print(f"  {c.key:<14} {c.label}: {c.blurb}  [{', '.join(s.label for s in c.sources)}]")
    print("Lengths (items per category): " + ", ".join(f"{k}={v}" for k, v in catalog.LENGTHS.items()))
    print("Reasoning: direct (letter-only multiple choice, cheapest) or cot (each benchmark's step-by-step prompt)")


def choose(a):
    missing = [f"--{k}" for k in ("models", "categories", "length") if not getattr(a, k)]
    need_terminal(missing)
    if not a.models:
        a.models = ask_list("Which models?", [(m.key, f"{m.label}  (~{m.measured_tps:g} tok/s)") for m in models.on_disk()],
                            missing=missing)
    elif a.models == "all":
        a.models = [m.key for m in models.on_disk()]
    else:
        a.models = a.models.split(",")
    if not a.categories:
        a.categories = ask_list("Which categories? (one or several)",
                                [(c.key, f"{c.label}: {c.blurb}") for c in catalog.CATEGORIES.values()],
                                missing=missing)
    elif a.categories == "all":
        a.categories = list(catalog.CATEGORIES)
    else:
        a.categories = a.categories.split(",")
    if not os.environ.get("EVALKIT_UNDER_MEMGUARD") and all(c in catalog.CATEGORIES for c in a.categories):
        check_docker(a.categories)              # before the length menu, not after every question
    if not a.length:
        a.length = ask_one("How long?", [(k, f"{k}: {v} questions per category") for k, v in catalog.LENGTHS.items()],
                           missing=missing)
    bad = [m for m in a.models if m not in models.BY_KEY] + [c for c in a.categories if c not in catalog.CATEGORIES]
    if bad or (a.length not in catalog.LENGTHS and not str(a.length).isdigit()):
        unknown_choice(bad or [a.length])
    # keep registry order for models (colour slots) and catalog order for categories
    a.models = [m.key for m in models.MODELS if m.key in a.models]
    a.categories = [c for c in catalog.CATEGORIES if c in a.categories]
    return a


def validate_flags(a):
    """Usage checks on the flags that were given, before any environment check (exit 2 before exit 3): unknown keys,
    a bad --parallel spec, and missing choices when there is no terminal to ask in. 2026-11-20: with the GPU busy, a
    typo used to come back as GPU_BUSY, which hides the fix."""
    bad = []
    if a.models and a.models != "all":
        bad += [m for m in a.models.split(",") if m not in models.BY_KEY]
    if a.categories and a.categories != "all":
        bad += [c for c in a.categories.split(",") if c not in catalog.CATEGORIES]
    if a.length and a.length not in catalog.LENGTHS and not str(a.length).isdigit():
        bad.append(a.length)
    if bad:
        unknown_choice(bad)
    parse_parallel(a.parallel)
    need_terminal([f"--{k}" for k in ("models", "categories", "length") if not getattr(a, k)] +
                  ([] if a.yes or a.detach else ["--yes"]))


def unknown_choice(bad):
    fail("UNKNOWN_CHOICE", f"unknown model, category or length: {', '.join(map(str, bad))}",
         f"use keys from python -m evalkit.run --list (models: {','.join(models.BY_KEY)}; lengths: "
         f"{', '.join(catalog.LENGTHS)} or a number)")


def check_gpu():
    busy = subprocess.run(["pgrep", "-c", "-x", "llama-server"],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          timeout=60).stdout.strip()
    if busy not in ("", "0"):
        fail("GPU_BUSY", f"{busy} llama-server process(es) already running; the GPU is taken",
             "stop it (pkill -x llama-server if it is yours), then rerun the same command", EXIT_ENV)


def check_docker(categories):
    sandboxed = [c for c in categories if any(s.sandbox for s in catalog.CATEGORIES[c].sources)]
    if sandboxed and subprocess.run(["docker", "info"], capture_output=True, stdin=subprocess.DEVNULL,
                                    timeout=60).returncode != 0:
        fail("DOCKER_DOWN", f"{', '.join(sandboxed)} run code in Docker, but Docker is not running",
             "start Docker (sudo systemctl start docker), wait until `docker info` succeeds, then rerun (or drop those categories)", EXIT_ENV)


def parse_remote(spec):
    """'qwen35-4b=http://127.0.0.1:18201,inkling2-mini=http://127.0.0.1:18202' -> {key: base URL without /v1}.
    2.4.0: models served elsewhere (a rented pod through `lium port-forward`); evalkit never starts or stops them."""
    out = {}
    for part in (spec or "").split(","):
        if not part.strip():
            continue
        k, _, url = part.partition("=")
        k, url = k.strip(), url.strip().rstrip("/")
        if k not in models.BY_KEY or not url.startswith(("http://", "https://")):
            fail("BAD_REMOTE", f"--remote entry {part!r} is not <model key>=http://host:port",
                 "e.g. --remote qwen35-4b=http://127.0.0.1:18201 (the server's base URL, no /v1)")
        out[k] = url[:-3] if url.endswith("/v1") else url
    if len(set(out.values())) < len(out):
        fail("BAD_REMOTE", "--remote gives the same server URL to two models",
             "give each model its own server (its own port)")
    return out


def remote_healthy(base, wait_s=120):
    t0 = time.time()
    while time.time() - t0 < wait_s:
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(3)
    return False


def preflight(a):
    """Environment checks before memguard queues the run; each failure exits 3 (or 4 for a missing file).
    main() runs check_gpu() before the menus and choose() runs check_docker() right after the categories,
    so nobody answers every menu just to be refused (observation 0001)."""
    if set(a.models) - set(parse_remote(getattr(a, "remote", None))):     # every model remote: no local GPU used
        check_gpu()
    check_docker(a.categories)
    for m in a.models:
        if not models.BY_KEY[m].file.exists():
            fail("MODEL_FILE_MISSING", f"model file for {m} not found: {models.BY_KEY[m].file}",
                 f"download it there, set EVALKIT_GGUF_DIR, or leave {m} out of --models", EXIT_MISSING)


def healthy():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def parse_parallel(spec):
    """'dense=32,moe=16,qwen38-27b=32:16384' -> {'dense': (32, None), 'moe': (16, None), 'qwen38-27b': (32, 16384)}.
    Keys: dense, moe, or a model key (wins over its type). Value: slots, optionally ':pool' (shared KV tokens).
    None/'' -> {} (every model keeps models.SLOTS)."""
    out = {}
    for part in (spec or "").split(","):
        if part.strip():
            k, _, v = part.partition("=")
            k, (n, _, pool) = k.strip(), v.strip().partition(":")
            if (k not in ("dense", "moe") and k not in models.BY_KEY) or not n.isdigit() or int(n) < 1 or \
                    (pool and not pool.isdigit()):
                fail("BAD_PARALLEL", f"--parallel entry {part!r} is not dense=N, moe=N or <model>=N[:pool]",
                     "e.g. --parallel dense=32,moe=16 or --parallel gemma-12b=32:32768 (pool = shared cache tokens)")
            out[k] = (int(n), int(pool) if pool else None)
    return out


def slots_for(m, par):
    """(slots, pool) for model m: its own key first, then its type, else (models.SLOTS, None)."""
    return par.get(m.key) or par.get("moe" if m.moe else "dense") or (models.SLOTS, None)


def start_server(m, log_path, slots=None, pool=None, kv=None):
    env = dict(os.environ, PATH=CUDA + os.pathsep + os.environ.get("PATH", ""),
               LD_LIBRARY_PATH=CUDA + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""),   # Linux loads CUDA libs from here
               **m.env)
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen([config.get(m.server)] + models.server_args(m, PORT, slots, pool, kv), stdout=log,
                            stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while not healthy():
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}; see {log_path}")
        if time.time() - t0 > 900:
            proc.kill()
            raise RuntimeError("model took more than 15 min to load")
        time.sleep(2)
    return proc, time.time() - t0


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()


def score_value(sample):
    """True/False from the first scorer of a sample (C/I letters, 1/0, or IFEval's prompt-level strict flag)."""
    if not sample.scores:
        return None
    v = next(iter(sample.scores.values())).value
    if isinstance(v, dict):
        for k in ("prompt_level_strict", "prompt_level_strict_acc", "accuracy"):
            if k in v:
                return bool(v[k])
        v = next(iter(v.values()))
    if isinstance(v, str):
        return v.upper() == "C"
    try:
        return float(v) >= 0.999
    except (TypeError, ValueError):
        return None


META_KEYS = ("subject", "level", "language", "dataset_name", "category", "context_condition", "question_polarity",
             "ptype", "subset_name", "dataset_type")
RETRY_MARK = "Reply with only one line in the form"


def error_kind(s, correct):
    """Why a row has no score (2.4.0; ai-evals library: grader failures must never read as model failures).
    None when scored; sandbox (Docker), grader (the scorer raised, or gave no readable score), server (the request
    failed), other. Errored rows stay out of every denominator either way; this says whose failure it was."""
    if not s.error:
        return None if correct is not None else "grader"
    msg = s.error.message or ""
    head = msg.split(":", 1)[0].lower()            # the exception type; the message itself can quote the prompt
    if any(k in head for k in ("modelgenerate", "apiconnection", "apistatus", "apitimeout", "timeout", "ratelimit",
                               "connection", "http")):
        return "server"
    # past the model-error check, the message no longer embeds a request, so its text is safe to read
    frames = " ".join(re.findall(r'File "([^"]+)"', getattr(s.error, "traceback", "") or "")).lower()
    low = f"{msg.lower()} {frames}"
    if "sandbox" in low or "docker" in low:
        return "sandbox"
    if "scorer" in low:
        return "grader"
    if any(k in msg.lower() for k in ("apiconnection", "apitimeout", "connection refused", "timed out")):
        return "server"
    return "other"


def letter_confidence(s):
    """Probability of the chosen answer letter, renormalised over the valid letters in the top-10 logprobs at the
    token right after 'ANSWER:'. None when the server sent no logprobs or no answer letter was found."""
    import math
    import re
    try:
        lp = s.output.choices[0].logprobs
    except (AttributeError, IndexError):
        return None
    if not lp or not getattr(lp, "content", None) or not s.choices:
        return None
    letters = {chr(65 + i) for i in range(len(s.choices))}
    text = ""
    for tok in lp.content:
        t = tok.token.strip()
        if t in letters and re.search(r"ANSWER:\s*$", text, re.I):
            probs = {}
            for alt in tok.top_logprobs or []:
                k = alt.token.strip()
                if k in letters:
                    probs[k] = probs.get(k, 0.0) + math.exp(alt.logprob)
            probs.setdefault(t, math.exp(tok.logprob))
            tot = sum(probs.values())
            return {"conf": round(probs[t] / tot, 5), "mass": round(tot, 4),
                    "dist": {k: round(v / tot, 4) for k, v in sorted(probs.items())}}
        text += tok.token
    return None


def prompt_text(inp):
    """Sample input as plain text: the string itself, or the user messages' text joined."""
    if isinstance(inp, str):
        return inp
    return "\n\n".join(m.text for m in inp if getattr(m, "role", "") == "user")


def sidecar_prompt(s):
    """Text of user messages before the first assistant message; fall back to s.input behaviour."""
    msgs = s.messages or []
    out = []
    for m in msgs:
        r = getattr(m, "role", "")
        if r == "assistant":
            break
        if r == "user":
            out.append(m.text)
    if out:
        return "\n\n".join(out)
    return prompt_text(s.input)


def sidecar_target(t):
    if isinstance(t, str) or t is None:
        return t
    return "\n".join(str(x) for x in t)


def rows_from_logs(logs, model_key, items=None):
    """results.jsonl rows (short fields). Pass a list as `items` to also collect the full text for items.jsonl."""
    out = []
    for lg in logs:
        for s in lg.samples or []:
            if (getattr(s, "epoch", 1) or 1) != 1:     # one row per question even if a task ran several epochs
                continue
            md = s.metadata or {}
            ot = sum((u.output_tokens or 0) for u in (s.model_usage or {}).values())
            it = sum((u.input_tokens or 0) for u in (s.model_usage or {}).values())
            err = str(s.error.message)[:300] if s.error else None
            sc = next(iter(s.scores.values())) if s.scores else None
            retry = any(getattr(mm, "role", "") == "user" and RETRY_MARK in str(mm.content) for mm in (s.messages or []))
            correct = None if err else score_value(s)
            out.append({"model": model_key, "category": md.get("evalkit_category"), "source": md.get("evalkit_source"),
                        "sample_id": str(s.id), "correct": correct, "error_kind": error_kind(s, correct), "output_tokens": ot,
                        "input_tokens": it, "time_s": round(s.total_time, 2) if s.total_time else None, "error": err,
                        "answer": (str(sc.answer)[:120] if sc and sc.answer is not None else None),
                        "target": str(s.target)[:120], "n_choices": len(s.choices) if s.choices else None,
                        "retry": retry, "lp": letter_confidence(s),
                        **({"blind": True} if md.get("evalkit_blind") else {}),
                        "meta": {k: str(getattr(md[k], "name", md[k]))[:60] for k in META_KEYS if k in md}})   # enums by name: str() of an enum changes between versions
            if items is not None:
                replies = [mm.text for mm in (s.messages or [])
                           if getattr(mm, "role", "") == "assistant" and (mm.text or "").strip()]
                items.append({k: out[-1][k] for k in ("model", "category", "source", "sample_id")} | {
                    "prompt": sidecar_prompt(s),
                    "output": "\n\n--- next reply ---\n\n".join(replies) if replies else (s.output.completion if s.output else None),
                    "answer": None if sc is None or sc.answer is None else str(sc.answer), "target": sidecar_target(s.target),
                    "choices": list(s.choices) if s.choices else None,
                    "grader_reason": getattr(sc, "explanation", None), "retry": retry})
    return out


def execute(a):
    from inspect_ai import eval as inspect_eval
    rid = time.strftime("%Y%m%d-%H%M") + f"-{a.length}"
    rd = Path(a.run) if getattr(a, "run", None) else RUNS / rid
    rid = rd.name
    (rd / "logs").mkdir(parents=True, exist_ok=True)
    n = catalog.LENGTHS.get(a.length, a.length)
    print(f"Building tasks ({', '.join(a.categories)}, {n} items per category)...", flush=True)
    built = catalog.build_tasks(a.categories, a.length, a.reasoning)
    tasks = [t for _, _, t in built]
    blind_tasks = [t for _, _, t in catalog.build_blind_tasks(a.categories, a.length, a.reasoning)] if getattr(a, "blind", False) else []
    pal = palette.load(len(a.models))
    run = {"run_id": rid, "started": time.strftime("%Y-%m-%d %I:%M %p"), "length": a.length, "reasoning": a.reasoning,
           "items_per_category": n, "models": [], "categories": [
               {"key": c, "label": catalog.CATEGORIES[c].label, "blurb": catalog.CATEGORIES[c].blurb,
                "version": catalog.CATEGORY_VERSION.get(c, 1)} for c in a.categories],
           "sources": {s.key: s.label for c in a.categories for s in catalog.CATEGORIES[c].sources},
           "palette": {m: {k: pal[m][k] for k in ("surface", "colors", "names", "wada_combinations")}
                       for m in ("light", "dark")}}
    stub = rd / "run.json"
    if stub.exists():
        run["queued"] = json.loads(stub.read_text(encoding="utf-8")).get("queued")
    run["skipped"] = []
    run["status"] = "running"
    run["pid"] = os.getpid()
    run["code"] = code_version()
    run["planned_models"] = list(a.models)
    run["n_tasks"] = len(tasks) + len(blind_tasks)
    if blind_tasks:
        run["blind"] = True
    run["current"] = None
    (rd / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    os.environ["LLAMACPP_BASE_URL"] = f"http://127.0.0.1:{PORT}/v1"
    os.environ.setdefault("LLAMACPP_API_KEY", "local")
    par, kv = parse_parallel(getattr(a, "parallel", None)), getattr(a, "kv", None)
    remote = parse_remote(getattr(a, "remote", None))
    if remote:
        run["remote"] = remote
    for mk in a.models:
        if (rd / "finish").exists():
            run["skipped"].extend(a.models[a.models.index(mk):])
            break
        skip_file = rd / "skip.txt"
        if skip_file.exists() and mk in [ln.strip() for ln in skip_file.read_text(encoding="utf-8").splitlines()]:
            run["skipped"].append(mk)
            print(f"  skipping {mk} (--skip)", flush=True)
            continue
        m = models.BY_KEY[mk]
        slots, pool = slots_for(m, par)
        print(f"\n=== {m.label}: loading ({slots} slots, kv {kv or 'f16'})", flush=True)
        base = remote.get(mk)              # None: a local llama-server on PORT, started and stopped here
        entry = {"key": mk, "label": m.label, "file": str(m.file), "slots": slots, "pool": pool, "kv": kv or "f16",
                 "server_args": None if base else models.server_args(m, PORT, slots, pool, kv)}
        if provenance.needs_hash(m.file):
            print(f"  hashing {Path(m.file).name} (first time, cached after)", flush=True)
        entry["provenance"] = provenance.collect(m.file, config.get(m.server))
        if base:       # the local file's hash stands for the remote one only because the pod checks the same sha256
            entry["remote"] = base
            entry["provenance"]["server"] = {"remote": base}
            entry["provenance"]["gpus"] = [{"name": os.environ.get("EVALKIT_REMOTE_GPU", "remote (unknown GPU)")}]
        run["current"] = {"key": mk, "label": m.label, "started": time.time()}
        (rd / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
        proc, t_load = None, time.time()
        try:
            if base:
                if not remote_healthy(base):
                    raise RuntimeError(f"remote server {base} did not answer /health within 120 s")
                load_s = time.time() - t_load
            else:
                proc, load_s = start_server(m, rd / f"server-{mk}.log", slots, pool, kv)
        except RuntimeError as e:
            print(f"  failed to load: {e}", flush=True)
            entry["error"] = str(e)
            run["current"] = None
            run["models"].append(entry)
            continue
        base = base or f"http://127.0.0.1:{PORT}"
        entry["load_s"] = round(load_s, 1)
        entry["provenance"]["props"] = provenance.server_props(base)
        entry["lp_probe"] = lpcheck.probe(base, slots)
        print(lpcheck.line(entry["lp_probe"]), flush=True)
        t0 = time.time()
        blind_logs = []
        try:
            # a quick dataset has 3-12 items, so filling many slots needs several datasets in flight; the connection
            # limit (shared across tasks per model) still caps requests at `slots`
            def go(ts):
                return inspect_eval(ts, model="openai-api/llamacpp/local", model_base_url=f"{base}/v1",
                                    # without a cap Inspect retries a dead server forever and the run never moves on
                                    # (Fable review 2026-12-01); 8 backed-off retries ride out a tunnel reconnect
                                    max_retries=8, max_connections=slots,
                                    max_tasks=max(1, slots // models.SLOTS) if slots > models.SLOTS else 1,
                                    # many slots share the GPU, so one request runs slower than alone; the default ~10 min
                                    # client timeout cut and restarted long answers (round 2, 2026-11-19)
                                    **({"timeout": 3600} if slots > models.SLOTS else {}),
                                    log_dir=str(rd / "logs" / mk), log_format="json", display="plain",
                                    fail_on_error=False, retry_on_error=1, max_sandboxes=4)
            logs = go(tasks)
            entry["wall_s"] = round(time.time() - t0, 1)     # normal tasks only: listing.py learns timing from it
            if blind_tasks:
                tb = time.time()
                try:
                    blind_logs = go(blind_tasks)
                except Exception as e:          # a blind-pass failure must not lose the normal results
                    print(f"  blind probe failed: {e}", flush=True)
                    entry["blind_error"] = str(e)[:300]
                entry["blind_wall_s"] = round(time.time() - tb, 1)
        finally:
            entry.setdefault("wall_s", round(time.time() - t0, 1))
            if proc:
                stop_server(proc)
        items = []
        rows = rows_from_logs(logs, mk, items)
        # blind rows get no items.jsonl text: the item index matches on (model, category, source, sample_id)
        blind_rows = rows_from_logs(blind_logs, mk)
        with open(rd / "results.jsonl", "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows + blind_rows)
        with open(rd / "items.jsonl", "a", encoding="utf-8") as f:     # full text sidecar (rule book 7.6)
            f.writelines(json.dumps(r) + "\n" for r in items)
        ok = sum(1 for r in rows if r["correct"])
        entry["output_tokens_total"] = sum(r["output_tokens"] or 0 for r in rows)
        run["current"] = None
        run["models"].append(entry)
        print(f"  {m.label}: {ok}/{len(rows)} correct, {entry['wall_s']:.0f} s", flush=True)
        (rd / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    run["status"] = "finished"
    run["finished"] = time.strftime("%Y-%m-%d %I:%M %p")
    (rd / "run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    rerender(rd, do_publish=True)               # report.html + metrics.html, copied to the Desktop results folder
    (rd / "result.json").write_text(json.dumps({
        "run_id": run["run_id"],
        "report": str(rd / "report.html"),
        "metrics": str(rd / "metrics.html") if (rd / "metrics.html").exists() else None,
        "skipped": run["skipped"],
        "models": [{"key": e.get("key"), "wall_s": e.get("wall_s"), "error": e.get("error")} for e in run["models"]],
    }, indent=1), encoding="utf-8")


def publish(rd, a):
    """Copy report.html and metrics.html to the Desktop results folder as '<run> - N models - M categories - <page>.html'
    (the Windows naming). Rebuilt 2026-11-22: the original was lost in the transcript replay."""
    import shutil
    dest = Path(config.get("results_dir"))
    dest.mkdir(parents=True, exist_ok=True)
    stem = f"{rd.name} - {len(a.models)} models - {len(a.categories)} categories"
    out = []
    for page in ("report", "metrics"):
        src = rd / f"{page}.html"
        if src.exists():
            shutil.copy2(src, dest / f"{stem} - {page}.html")
            out.append(dest / f"{stem} - {page}.html")
    if not out:
        fail("PUBLISH_NEEDS_REPORT", f"{rd} has no report.html to publish", f"run --report {rd} first", EXIT_USAGE)
    return out


def rerender(rd, do_publish=False):
    """--report: rebuild report.html and metrics.html for a finished (or stopped) run; --publish copies them out."""
    if not (rd / "run.json").exists():
        fail("NO_RUN", f"no run.json in {rd}", "pass a folder from runs/ that holds run.json "
             "(newest first: ls -t runs)", EXIT_MISSING)
    from . import report
    print(f"Report: {report.render(rd)}")
    try:
        from . import metrics
        metrics.main([str(rd)])
    except Exception as e:                      # metrics must never cost the run its report
        print(f"metrics failed: {e}", flush=True)
    if do_publish:
        run = json.loads((rd / "run.json").read_text(encoding="utf-8"))
        a = argparse.Namespace(models=[m["key"] for m in run.get("models", [])],
                               categories=[c["key"] for c in run.get("categories", [])])
        for f in publish(rd, a):
            print(f"Published: {f}", flush=True)


def prefetch(categories, reasoning):
    """--prefetch: build every source's task once, which downloads and caches its dataset; no model, no GPU."""
    failed = 0
    for ck in categories:
        for src in catalog.CATEGORIES[ck].sources:
            t0 = time.time()
            try:
                n = len(src.build(reasoning).dataset)
                print(f"OK   {ck:<16} {src.key:<28} n={n:>6} {time.time() - t0:5.0f}s", flush=True)
            except Exception as e:                  # keep going: one broken source must not block the rest
                failed += 1
                print(f"FAIL {ck:<16} {src.key:<28} {type(e).__name__}: {str(e)[:120]}", flush=True)
    return 1 if failed else 0


def run_status(rd):
    from . import parallel_probe
    run = json.loads((rd / "run.json").read_text(encoding="utf-8"))
    st = run.get("status")
    pid = run.get("pid")
    if st == "finished" or (st is None and run.get("finished")):   # runs from before the status field: only "finished"
        state = "finished"
    else:
        alive = False
        if pid is not None and st in ("queued", "running"):
            try:
                os.kill(pid, 0)
                alive = True
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
        state = st if alive else "stopped (its process is gone)"
    done = [e["key"] for e in run.get("models", [])]
    cur_raw = run.get("current")
    cur = cur_raw if (cur_raw and state != "finished") else None
    current = None
    if cur:
        key = cur.get("key")
        started = cur.get("started") or time.time()
        minutes = round((time.time() - started) / 60, 1)
        ds_total = run.get("n_tasks")
        ds_finished = 0
        try:
            for f in sorted((rd / "logs" / str(key)).glob("*.json")):
                try:
                    j = json.loads(f.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    continue
                if j.get("status") != "started":
                    ds_finished += 1
        except OSError:
            pass
        if ds_finished > 0 and ds_total is not None:
            eta = round(minutes / ds_finished * (ds_total - ds_finished), 1)
        else:
            eta = None
        current = {"key": key, "label": cur.get("label"), "minutes": minutes,
                   "datasets_total": ds_total, "datasets_finished": ds_finished, "eta_min": eta}
    done_set = set(done)
    remaining = [k for k in run.get("planned_models", [])
                 if k not in done_set and (current is None or k != current["key"])]
    warnings = []
    if current is not None:
        log = rd / f"server-{current['key']}.log"
        if log.exists():
            cpu, full = parallel_probe.server_signals(log)
            if cpu > 0:
                warnings.append(f"{current['key']}: {cpu} layers on the CPU (slow)")
            if full > 0:
                warnings.append(f"{current['key']}: cache full {full} times (requests waited)")
    return {"run_dir": str(rd), "run_id": run["run_id"], "pid": pid, "state": state,
            "done": done, "current": current, "remaining": remaining, "warnings": warnings}


def find_run(path):
    if path:
        rd = Path(path)
    else:
        rd = None
        try:
            folders = sorted(RUNS.iterdir())
        except OSError:
            folders = []
        for d in folders:
            if (d / "run.json").exists():
                rd = d
        if rd is None:
            rd = RUNS
    if not (rd / "run.json").exists():
        fail("NO_RUN", f"no run.json in {rd}", "pass a folder from runs/ that holds run.json (newest first: ls -t runs)", EXIT_MISSING)
    return rd


def detach(a, cmd, env):
    rd = Path(a.run) if a.run else RUNS / (time.strftime("%Y%m%d-%H%M") + f"-{a.length}")
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "run.json").write_text(json.dumps({"run_id": rd.name, "status": "queued", "pid": os.getpid(),
                                             "planned_models": list(a.models),
                                             "queued": time.strftime("%Y-%m-%d %I:%M %p"),
                                             "started": None, "models": []}, indent=1), encoding="utf-8")
    log = open(rd / "run.log", "w")
    p = subprocess.Popen(cmd + ["--run", str(rd)], cwd=LAB, env=env, stdin=subprocess.DEVNULL,
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    stub = json.loads((rd / "run.json").read_text(encoding="utf-8"))
    if stub.get("status") == "queued":
        stub["pid"] = p.pid
        (rd / "run.json").write_text(json.dumps(stub, indent=1), encoding="utf-8")
    print(f"Detached: {rd.name} (pid {p.pid})")
    print(f"Log: {rd / 'run.log'}")
    print(f"Follow it with: python -m evalkit.run --status --run {rd}")
    return rd


def main(argv=None):
    ap = argparse.ArgumentParser(description="Benchmark local models by category; writes an HTML report.")
    ap.add_argument("--models", help="comma-separated keys or 'all' (default: ask)")
    ap.add_argument("--categories", help="comma-separated keys or 'all' (default: ask)")
    ap.add_argument("--length", help="quick | standard | full | a number of items per category (default: ask)")
    ap.add_argument("--reasoning", choices=["direct", "cot"], default="direct",
                    help="direct (default): multiple choice answered with a letter only, cheapest; cot: each "
                         "benchmark's own step-by-step prompt, several times the tokens")
    ap.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    ap.add_argument("--blind", action="store_true",
                    help="blind probe: after each model's normal tasks, rerun the multiple-choice items with the question hidden "
                         "(a score above chance means the options alone give the answer); reported separately, never in a score")
    ap.add_argument("--kv", choices=["f16", "q8_0"],
                    help="KV cache type: f16 (default) or q8_0 (half the cache memory, so bigger shared pools fit; "
                         "scores can shift by about a point)")
    ap.add_argument("--remote", metavar="<model>=http://host:port,...",
                    help="models already served elsewhere (e.g. a rented pod through lium port-forward): evalkit uses "
                         "that server instead of starting llama-server; give the server's slots with --parallel <model>=N")
    ap.add_argument("--parallel", metavar="dense=N,moe=N,<model>=N:pool",
                    help="'many requests at once' accelerant: N slots sharing one KV pool (max 4096 tokens each) and N concurrent "
                         "requests per model, by model type; unset types keep the default 4")
    ap.add_argument("--list", action="store_true", help="show models, categories and lengths")
    ap.add_argument("--list-json", action="store_true",
                    help="models, category groups, categories, lengths and results folder as JSON (for /eval-lab)")
    ap.add_argument("--estimate", action="store_true",
                    help="with --models and --categories: time for quick/standard/full/double as JSON, from measured "
                         "seconds per item in past runs where there are any")
    ap.add_argument("--report", metavar="RUN_DIR",
                    help="re-render report.html and metrics.html of an existing run (no models are run)")
    ap.add_argument("--compare", metavar="RUN1,RUN2",
                    help="rerun stability: per-item flips and score spread of the models shared by these runs (same items)")
    ap.add_argument("--publish", action="store_true",
                    help="with --report: also copy both pages to the Desktop results folder")
    ap.add_argument("--json", action="store_true", help="errors (and --status) as one JSON object, for scripts and agents")
    ap.add_argument("--status", nargs="?", const="", metavar="RUN_DIR", help="models done, current model, datasets, ETA and warnings of a run (default: the newest)")
    ap.add_argument("--run", help="run folder: the target of --skip/--finish (default: the newest), or the folder a new run writes into")
    ap.add_argument("--skip", help="comma-separated model keys to leave out of a running run (read between models)")
    ap.add_argument("--finish", action="store_true",
                    help="stop a running run after its current model; the report is still written")
    ap.add_argument("--detach", action="store_true",
                    help="start the run in the background and return at once (implies --yes); prints the log path")
    ap.add_argument("--prefetch", action="store_true",
                    help="download the datasets of --categories (no model, no GPU); prints OK/FAIL per source")
    ap.add_argument("--audit", action="store_true",
                    help="scorer self-audit, no model and no GPU: for every source of --categories (default all) at "
                         "--length (default quick) the reference answer must score right, an empty reply and a known-wrong "
                         "reply must score wrong; writes runs/audit-<time>/audit.json. Exit 0 = no defects, exit 1 = any defect")
    ap.add_argument("--show-config", action="store_true", help="every setting with its value and where it came from")
    ap.add_argument("--version", action="version", version=f"evalkit {__version__}")
    a = ap.parse_args(argv)
    global JSON_ERRORS
    JSON_ERRORS = a.json
    if a.show_config:
        return print(json.dumps({"config": str(config.config_path()), "settings": config.show()}, indent=1))
    if a.status is not None:
        rd = find_run(a.status or a.run)            # --status RUN_DIR or --status --run RUN_DIR
        st = run_status(rd)
        if a.json:
            print(json.dumps(st, indent=1))
            return None
        lines = [f"Run {st['run_id']}: {st['state']}"]
        if st["state"] in ("queued", "running") and st["pid"] is not None:
            lines[-1] = f"Run {st['run_id']}: {st['state']} (pid {st['pid']})"
        if st["done"]:
            lines.append(f"  done: {', '.join(st['done'])}")
        cur = st["current"]
        if cur:
            ds_part = (f"{cur['datasets_finished']}/{cur['datasets_total']} datasets"
                       if cur["datasets_total"] is not None else f"{cur['datasets_finished']} datasets")
            eta = f"ETA {cur['eta_min']} min" if cur["eta_min"] is not None else "ETA ?"
            lines.append(f"  now: {cur['key']}, {ds_part}, {cur['minutes']} min in, {eta}")
        if st["remaining"]:
            lines.append(f"  queued: {', '.join(st['remaining'])}")
        for w in st["warnings"]:
            lines.append(f"  warning: {w}")
        for ln in lines:
            print(ln)
        return None
    if a.skip or a.finish:
        rd = find_run(a.run)
        state = run_status(rd)["state"]
        if state not in ("queued", "running"):
            fail("RUN_NOT_RUNNING", f"{rd.name} is {state}, not running", "check --status, or pass --run <folder>", EXIT_ENV)
        if a.skip:
            keys = a.skip.split(",")
            planned = json.loads((rd / "run.json").read_text(encoding="utf-8")).get("planned_models", [])
            bad = [k for k in keys if k not in planned]
            if bad:
                unknown_choice(bad)
            with open(rd / "skip.txt", "a", encoding="utf-8") as f:
                for k in keys:
                    f.write(k + "\n")
            print(f"{rd.name}: will skip {', '.join(keys)} when its turn comes")
        if a.finish:
            (rd / "finish").touch()
            print(f"{rd.name}: will stop after the current model")
        return None
    if a.prefetch:
        if not a.categories:
            fail("PREFETCH_NEEDS_CATEGORIES", "--prefetch needs --categories", "e.g. --prefetch --categories all")
        ck = list(catalog.CATEGORIES) if a.categories == "all" else a.categories.split(",")
        if [c for c in ck if c not in catalog.CATEGORIES]:
            unknown_choice([c for c in ck if c not in catalog.CATEGORIES])
        return prefetch(ck, a.reasoning)
    if a.audit:
        from . import audit
        return audit.run_cli(a.categories, a.length)
    if a.publish and not a.report:
        fail("PUBLISH_NEEDS_REPORT", "--publish only copies the pages of an existing run",
             "add --report <run folder>, e.g. --report runs/<run id> --publish (newest first: ls -t runs)")
    if a.list:
        return show_list()
    if a.list_json or a.estimate:
        from . import listing
        if a.list_json:
            return print(json.dumps(listing.list_json(), indent=1))
        mk = [m.key for m in models.MODELS] if a.models == "all" else a.models.split(",") if a.models else []
        ck = list(catalog.CATEGORIES) if a.categories == "all" else a.categories.split(",") if a.categories else []
        bad = [m for m in mk if m not in models.BY_KEY] + [c for c in ck if c not in catalog.CATEGORIES]
        if bad:                                 # a typo first: its fix matters more than the missing flag
            unknown_choice(bad)
        if not (mk and ck):
            fail("ESTIMATE_NEEDS_CHOICE", "--estimate needs --models and --categories",
                 "e.g. --estimate --models qwen38-27b --categories all", EXIT_USAGE)
        return print(json.dumps(listing.estimate_json(mk, ck), indent=1))
    if a.report:
        return rerender(Path(a.report), a.publish)
    if a.compare:
        dirs = a.compare.split(",")
        if len(dirs) < 2:
            fail("BAD_COMPARE", "--compare needs at least two run folders", "e.g. --compare runs/A,runs/B")
        for d in dirs:
            if not (Path(d) / "results.jsonl").is_file():
                fail("MISSING_RUN", f"no results.jsonl in {d}", "pass finished run folders", EXIT_MISSING)
        from . import compare
        print(compare.text(compare.compare(dirs)))
        return 0
    validate_flags(a)                           # usage errors (exit 2) before the Plan and any environment check
    choose(a)
    n = catalog.LENGTHS.get(a.length, int(a.length) if str(a.length).isdigit() else 0)
    from . import listing
    est = listing.estimate_minutes(a.models, a.categories, n)       # same calibrated number as --estimate (2.4.0)
    print(f"\nPlan: {len(a.models)} model(s) x {len(a.categories)} categor{'y' if len(a.categories) == 1 else 'ies'} x "
          f"{n} questions = {len(a.models) * len(a.categories) * n} questions, roughly {est:.0f} min.")
    par = parse_parallel(a.parallel)
    if par:
        print("Parallel: " + ", ".join("{} = {} at once, pool {}".format(models.BY_KEY[k].label,
                                       *slots_for(models.BY_KEY[k], par)) for k in a.models))
    if not (a.yes or a.detach) and ask("Start? [y/N] ", ["--yes"]).strip().lower() not in ("y", "yes"):
        return print("cancelled")
    preflight(a)
    if not os.environ.get("EVALKIT_UNDER_MEMGUARD"):
        ram = max(models.BY_KEY[m].ram_gb for m in a.models)
        # memguard's budget only gates the start; OS file cache left by big model loads can keep free RAM just
        # under budget + reserve (2026-11-19: 17.2 GiB free vs 18 needed). EVALKIT_MEMGUARD_RAM overrides it.
        ram = int(os.environ.get("EVALKIT_MEMGUARD_RAM", ram))
        # Linux 2026-11-23: memguard is a bash launcher (~/.local/bin/memguard), so only a .py path goes through Python;
        # --parallel and --kv were dropped by the relaunch, so every run fell back to 4 slots and an f16 cache
        mg = [sys.executable, str(MEMGUARD)] if MEMGUARD.suffix == ".py" else [str(MEMGUARD)]
        vram = "0" if not set(a.models) - set(parse_remote(a.remote)) else "10"     # all remote: no local GPU
        cmd = mg + ["--ram", str(ram), "--vram", vram, "--",
                    sys.executable, "-m", "evalkit.run", "--models", ",".join(a.models), "--categories",
                    ",".join(a.categories), "--length", str(a.length), "--reasoning", a.reasoning, "--yes"]
        cmd += (["--parallel", a.parallel] if a.parallel else []) + (["--kv", a.kv] if a.kv else [])
        cmd += ["--blind"] if a.blind else []
        cmd += ["--remote", a.remote] if a.remote else []
        cmd += ["--run", a.run] if a.run else []
        env = dict(os.environ, EVALKIT_UNDER_MEMGUARD="1", PYTHONIOENCODING="utf-8")
        if a.detach:
            detach(a, cmd, env)
            return None
        return subprocess.run(cmd, cwd=LAB, env=env).returncode
    execute(a)


if __name__ == "__main__":
    sys.exit(main() or 0)
