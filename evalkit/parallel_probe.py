"""Probe the "many requests at once" accelerant on REAL eval prompts: slots and shared-pool size per model.

v2 (2026-11-19). v1 sent four short toy prompts with 160-token answers; it picked a 16k pool for Gemma 4 12B that
starved on real items ("failed to find a memory slot", 467 retries), and the 32k fallback put a layer on the CPU and
ran that model ~2x SLOWER than 4 slots. v2 therefore:
  - uses real prompts: 2 items per category from catalog.build_tasks (cached in runs/probe-prompts.json), answers up
    to MAX_TOKENS, each request capped at 4096 tokens like a real run;
  - tries the slot cap (e.g. 32 dense / 16 MoE) AND half of it, each with pools POOLS (<= slots x 4096), stopping a
    slot level's pools as soon as a layer lands on the CPU (bigger pools only make that worse);
  - counts failures, not just speed: layers on the CPU (server load log), cache-full events ("failed to find a memory
    slot"), failed requests, and the slowest request's tokens/sec;
  - measures the 4-slot f16 baseline on the same prompts.
Choice per model: among CLEAN settings (no more CPU layers than the baseline, no cache-full events, no failed requests, slowest request >=
MIN_REQ_TPS), the fastest; within 5% of it, the bigger pool. It must beat the baseline by MIN_GAIN, else the model
keeps 4 slots.

  python -m evalkit.parallel_probe --models qwen35-9b,gemma-12b [--dense 32 --moe 16 --kv q8_0]
Prints 'SPEC: key=N:pool,...' for `evalkit.run --parallel` (key=4 means: no parallel for that model) and writes
runs/parallel-probe-<time>/probe.json.
"""
import argparse
import concurrent.futures as cf
import json
import re
import time
import urllib.request
from pathlib import Path

from . import catalog, models
from . import run as R

MAX_TOKENS = 768   # real runs allow 1024-1536 for code and math; 768 keeps cache pressure realistic
MIN_REQ_TPS = 0.5     # a 1536-token answer then takes <= 51 min, inside the round's 1 h request timeout
MIN_GAIN = 1.05
POOLS = (16384, 32768, 65536)
MAX_PROMPT_CHARS = 12000   # ~3.4k tokens: leaves room for the answer inside the 4096-token per-request cap
PROMPT_CACHE = R.RUNS / "probe-prompts.json"


def _text(inp):
    if isinstance(inp, str):
        return inp
    return "\n".join(getattr(m, "text", "") or "" for m in inp)


def real_prompts(per_category=4):
    """Real eval prompts, a few per category, mixed long and short; cached because building tasks takes minutes."""
    key = f"{catalog.CATALOG}:{per_category}"
    if PROMPT_CACHE.exists():
        cached = json.loads(PROMPT_CACHE.read_text(encoding="utf-8"))
        if cached.get("key") == key:
            return cached["prompts"]
    out = []
    for _, _, task in catalog.build_tasks(list(catalog.CATEGORIES), per_category, "direct"):
        for s in list(task.dataset)[:per_category]:
            t = _text(s.input).strip()
            if t and len(t) <= MAX_PROMPT_CHARS:
                out.append(t)
    R.RUNS.mkdir(exist_ok=True)
    PROMPT_CACHE.write_text(json.dumps({"key": key, "prompts": out}), encoding="utf-8")
    return out


def _ask(prompt):
    body = json.dumps({"model": "local", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                       "max_tokens": MAX_TOKENS}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{R.PORT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer local"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.loads(r.read())
        return (d.get("usage") or {}).get("completion_tokens", 0), time.time() - t0, None
    except Exception as e:                      # a failed request is a result, not a crash
        return 0, time.time() - t0, str(e)[:120]


def server_signals(log_path):
    """(layers on the CPU, cache-full events) from a llama-server log."""
    txt = Path(log_path).read_text(encoding="utf-8", errors="replace")
    m = re.search(r"offloaded (\d+)/(\d+) layers to GPU", txt)
    cpu = int(m.group(2)) - int(m.group(1)) if m else len(set(re.findall(r"layer (\d+) is assigned to device CPU", txt)))
    return cpu, txt.count("failed to find a memory slot")


def is_clean(r, base_cpu=0):
    """No more CPU layers than the 4-slot baseline, no cache-full events, no failed requests, no crawling request."""
    return (r["cpu_layers"] <= base_cpu and r["cache_full_events"] == 0 and r["failed_requests"] == 0
            and r["slowest_req_tok_s"] >= MIN_REQ_TPS)


def measure(m, slots, pool, kv, prompts, log_path, concurrent=None, base_cpu=0):
    concurrent = concurrent or slots
    tag = {"slots": slots, "pool": pool, "kv": kv or "f16", "requests": concurrent}
    try:
        proc, load_s = R.start_server(m, log_path, slots, pool, kv)
    except Exception as e:
        return dict(tag, error=f"failed to start: {str(e)[:200]}")
    try:
        _ask("Say hello in five words.")        # warm-up
        batch = [prompts[i % len(prompts)] for i in range(concurrent)]
        t0 = time.time()
        with cf.ThreadPoolExecutor(concurrent) as ex:
            res = list(ex.map(_ask, batch))
        wall = time.time() - t0
    finally:
        R.stop_server(proc)
    toks = sum(t for t, _, _ in res)
    failed = [e for _, _, e in res if e]
    rates = [t / s for t, s, e in res if not e and s > 0 and t > 0]
    cpu, full = server_signals(log_path)
    r = dict(tag, tok_s=round(toks / wall, 1), slowest_req_tok_s=round(min(rates), 2) if rates else 0.0,
             failed_requests=len(failed), cache_full_events=full, cpu_layers=cpu, wall_s=round(wall, 1),
             load_s=round(load_s, 1))
    if failed:
        r["first_failure"] = failed[0]
    # "no MORE layers on the CPU than the 4-slot baseline": a model that spills by design (Qwen3.8 27B) has CPU
    # layers at 4 slots too, and parallel serving is exactly what helps it (spill-speedup-research F4)
    r["clean"] = is_clean(r, base_cpu)
    return r


def choose(results, base):
    clean = [r for r in results if r.get("clean")]
    if not clean:
        return None
    top = max(r["tok_s"] for r in clean)
    pick = max((r for r in clean if r["tok_s"] >= 0.95 * top), key=lambda r: (r["pool"], r["tok_s"]))
    if base.get("tok_s") and pick["tok_s"] < MIN_GAIN * base["tok_s"]:
        return None
    return pick


def _line(r):
    if r.get("error"):
        return r["error"]
    return (f"{r['tok_s']} tok/s total, slowest request {r['slowest_req_tok_s']} tok/s, {r['cpu_layers']} layers on "
            f"CPU, {r['cache_full_events']} cache-full, {r['failed_requests']} failed" + ("  CLEAN" if r["clean"] else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", required=True)
    ap.add_argument("--dense", type=int, default=32, help="slot cap for dense models (half of it is tried too)")
    ap.add_argument("--moe", type=int, default=16, help="slot cap for MoE models (half of it is tried too)")
    ap.add_argument("--kv", default="q8_0", choices=["f16", "q8_0"])
    a = ap.parse_args(argv)
    bad = [k for k in a.models.split(",") if k not in models.BY_KEY]
    if bad:
        R.unknown_choice(bad)
    R.check_gpu()
    print("Collecting real prompts (cached after the first time)...", flush=True)
    prompts = real_prompts()
    print(f"{len(prompts)} prompts, {min(map(len, prompts))}-{max(map(len, prompts))} characters", flush=True)
    out_dir = R.RUNS / f"parallel-probe-{time.strftime('%Y%m%d-%H%M')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    report, spec = {"code": R.code_version(), "max_tokens": MAX_TOKENS, "n_prompts": len(prompts)}, []
    for mk in a.models.split(","):
        m = models.BY_KEY[mk]
        cap = a.moe if m.moe else a.dense
        print(f"probe {mk} baseline (4 slots, f16, 4 requests): starting", flush=True)
        base = measure(m, models.SLOTS, None, None, prompts, out_dir / f"server-{mk}-base.log")
        print(f"probe {mk} baseline: {_line(base)}", flush=True)
        res = []
        for slots in sorted({cap, max(8, cap // 2)}, reverse=True):
            for pool in (p for p in POOLS if p <= slots * models.CTX_PER_SLOT):
                print(f"probe {mk} @ {slots} at once, pool {pool}, {a.kv}: starting", flush=True)
                r = measure(m, slots, pool, a.kv, prompts, out_dir / f"server-{mk}-{slots}-{pool}.log",
                            base_cpu=base.get("cpu_layers", 0))
                res.append(r)
                print(f"probe {mk} @ {slots}/{pool}: {_line(r)}", flush=True)
                if r.get("cpu_layers", 0) > base.get("cpu_layers", 0):
                    break                       # a bigger pool only pushes more of the model off the GPU
        pick = choose(res, base)
        report[mk] = {"baseline": base, "results": res, "chosen": pick}
        if pick:
            spec.append(f"{mk}={pick['slots']}:{pick['pool']}")
            print(f"probe {mk}: chosen {pick['slots']} at once, pool {pick['pool']} "
                  f"({pick['tok_s'] / base['tok_s']:.1f}x the 4-slot baseline)" if base.get("tok_s") else "", flush=True)
        else:
            spec.append(f"{mk}={models.SLOTS}")
            print(f"probe {mk}: no clean setting beat 4 slots by {int((MIN_GAIN - 1) * 100)}%; keeping 4 slots", flush=True)
        (out_dir / "probe.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"probe results: {out_dir / 'probe.json'}")
    print("SPEC: " + ",".join(spec), flush=True)


if __name__ == "__main__":
    main()
