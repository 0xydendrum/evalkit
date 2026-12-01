"""Model accelerants (speculative decoding) for an evalkit round, picked per model by measured tokens/sec.

For each model, every candidate in CANDIDATES (always including "none") is started on llama-server with the eval's own
settings (4 slots, thinking off), warmed up, then timed on 4 parallel generation requests (math working, code, a
written answer, a list), the eval's real concurrency. The fastest candidate wins only if it beats "none" by >= MIN_GAIN;
otherwise the model runs without an accelerant. Every measurement is returned for run.json.

Greedy speculative decoding should not change answers at temperature 0 (the main model verifies every drafted token),
so an accelerated round doubles as a fidelity check: same items, same scores within the noise floor, less time.
Helper files and flags follow spilltune (D:/Dump/Projects/spilltune): -md <helper> -ngld 99 --spec-type <type>
--spec-draft-n-max <n>, and a --fit-target that leaves VRAM for the helper.
"""
import concurrent.futures as cf
import json
import time
import urllib.request

from . import models

GGUF = models.GGUF
MIN_GAIN = 1.05
MAX_TOKENS = 200


def _helper(path, spec_type, n_max, reserve_mib):
    mib = int(path.stat().st_size / 2**20) + reserve_mib
    return ["-md", str(path), "-ngld", "99", "--spec-type", spec_type, "--spec-draft-n-max", str(n_max),
            "--fit-target", str(mib)]


NGRAM = ["--spec-type", "ngram-mod"]
DRAFTS = GGUF / "drafts"


def _dflash(fname, n_max):
    """DFlash block drafter (z-lab); 16 guesses for dense targets, 8 for MoE (spilltune's starting points)."""
    return lambda: _helper(DRAFTS / fname, "draft-dflash", n_max, 1100)


# 2026-11-19: DFlash drafts downloaded for the dense models after the user asked why n-gram was picked (only the 26B's
# draft was on disk before). Q4_K_M GGUFs from Anbeeld (same source as the 26B draft that already ran here) and z-lab.
CANDIDATES = {
    "gemma-e2b": [("ngram", "n-gram (draft-free)", NGRAM)],
    "qwen35-9b": [("dflash", "DFlash draft (16 guesses)", _dflash("qwen35-9b-dflash-Q4_K_M.gguf", 16)),
                  ("ngram", "n-gram (draft-free)", NGRAM)],
    "gemma-12b": [("dflash", "DFlash draft (16 guesses)", _dflash("gemma4-12B-it-DFlash-Q4_K_M.gguf", 16)),
                  ("ngram", "n-gram (draft-free)", NGRAM),
                  ("e2b-draft", "Gemma 4 E2B draft", lambda: _helper(GGUF / "gemma-4-E2B-it-Q3_K_M.gguf",
                                                                     "draft-simple", 4, 300))],
    "gemma-26b-a4b": [("mtp", "MTP head (4 guesses)", lambda: _helper(GGUF / "mtp-gemma-4-26B-A4B-it.gguf",
                                                                      "draft-mtp", 4, 300)),
                      ("dflash", "DFlash draft (8 guesses)", _dflash("gemma4-26b-a4b-it-dflash-Q4_K_M.gguf", 8)),
                      ("ngram", "n-gram (draft-free)", NGRAM)],
    "qwen35-35b-a3b": [("dflash", "DFlash draft (8 guesses)", _dflash("Qwen3.5-35B-A3B-DFlash-Q4_K_M.gguf", 8)),
                       ("ngram", "n-gram (draft-free)", NGRAM)],
    # Qwen3.8 27B: a z-lab DFlash2 draft, and one built-in next-token (nextn) layer usable as MTP with no file
    "qwen38-27b": [("dflash", "DFlash2 draft (16 guesses)", _dflash("Qwen3.8-27B-DFlash2-Q4_K_M.gguf", 16)),
                   ("mtp-builtin", "built-in MTP layer (3 guesses)",
                    ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--fit-target", "1300"]),
                   ("ngram", "n-gram (draft-free)", NGRAM)],
}

PROMPTS = [
    "A shop sells pencils at 3 for $1.20 and erasers at $0.45 each. Maya buys 18 pencils and 7 erasers and pays with "
    "a $20 bill. How much change does she get? Show your working step by step.",
    "Write a Python function merge_intervals(intervals) that merges overlapping [start, end] intervals and returns "
    "them sorted. Include a short docstring and two example calls.",
    "Explain in about 150 words why the sky looks blue during the day and red at sunset.",
    "List ten countries in Africa with their capital cities, one per line, as 'Country: Capital'.",
]


def _ask(port, prompt):
    body = json.dumps({"model": "local", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                       "max_tokens": MAX_TOKENS}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    t = d.get("timings") or {}
    return {"tokens": (d.get("usage") or {}).get("completion_tokens", 0),
            "text": d["choices"][0]["message"]["content"] or "",
            "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")}


def _batch(port):
    t0 = time.time()
    with cf.ThreadPoolExecutor(len(PROMPTS)) as ex:
        res = list(ex.map(lambda p: _ask(port, p), PROMPTS))
    return res, time.time() - t0


def _logprobs_ok(port):
    body = json.dumps({"model": "local", "messages": [{"role": "user", "content": "Reply with only: ANSWER: B"}],
                       "temperature": 0, "max_tokens": 8, "logprobs": True, "top_logprobs": 5}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.loads(r.read())
        return bool((d["choices"][0].get("logprobs") or {}).get("content"))
    except Exception:
        return False


def measure(m, extra, start_server, stop_server, port, log_path):
    """Start the server with `extra` args, warm up, time one 4-way batch. Returns a dict (error on failure)."""
    saved = list(m.extra)
    m.extra = saved + list(extra)
    try:
        proc, load_s = start_server(m, log_path)
    except Exception as e:
        m.extra = saved
        return {"error": f"failed to start: {str(e)[:200]}"}
    try:
        _ask(port, "Say hello in five words.")              # warm-up (graphs, caches)
        res, wall = _batch(port)
        toks = sum(r["tokens"] for r in res)
        dn = sum(r["draft_n"] or 0 for r in res)
        da = sum(r["draft_accepted"] or 0 for r in res)
        return {"tok_s": round(toks / wall, 2), "tokens": toks, "wall_s": round(wall, 1), "load_s": round(load_s, 1),
                "draft_acceptance": round(da / dn, 3) if dn else None, "logprobs": _logprobs_ok(port),
                "texts": [r["text"] for r in res]}
    except Exception as e:
        return {"error": f"probe failed: {str(e)[:200]}"}
    finally:
        stop_server(proc)
        m.extra = saved


def pick(m, start_server, stop_server, port, log_dir, say=print):
    """Measure 'none' and every candidate for model m; return (choice dict, all measurements)."""
    cands = [("none", "no accelerant", [])] + [(k, lab, a() if callable(a) else a) for k, lab, a in CANDIDATES.get(m.key, [])]
    out = {}
    for key, label, args in cands:
        say(f"  accelerant probe {m.key} / {key}: starting", flush=True)
        r = measure(m, args, start_server, stop_server, port, log_dir / f"probe-{m.key}-{key}.log")
        r.update({"label": label, "args": args})
        out[key] = r
        say(f"  accelerant probe {m.key} / {key}: " + (r.get("error") or
            f"{r['tok_s']} tok/s, acceptance {r['draft_acceptance']}, logprobs {r['logprobs']}"), flush=True)
    base = out["none"].get("tok_s") or 0
    for key, r in out.items():
        if key != "none" and r.get("texts") and out["none"].get("texts"):
            r["same_text_as_none"] = sum(a == b for a, b in zip(r["texts"], out["none"]["texts"]))
    best = max((k for k in out if k != "none" and out[k].get("tok_s")), key=lambda k: out[k]["tok_s"], default=None)
    if best and base and out[best]["tok_s"] >= MIN_GAIN * base:
        choice = {"key": best, "label": out[best]["label"], "args": out[best]["args"],
                  "speedup": round(out[best]["tok_s"] / base, 2)}
    else:
        choice = {"key": "none", "label": "no accelerant", "args": [],
                  "speedup": 1.0, "why": (f"best candidate {best} at {out[best]['tok_s']} tok/s vs {base} without"
                                          if best else "no candidate ran")}
    for r in out.values():
        r.pop("texts", None)
    return choice, out
