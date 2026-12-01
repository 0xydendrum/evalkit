"""Rerun stability (2.4.0, `--compare RUN1,RUN2,...`): score spread and per-item flips of the models shared by runs.

One run's score hides run-to-run noise: the same items rerun can flip (ai-evals library: a binary verdict was 76%
evaluation noise; identical seeds still moved 5 of 1319 GSM8K answers). Compare runs of one catalog version only.
"""
import json
from pathlib import Path


def _load(d):
    d = Path(d)
    run = json.loads((d / "run.json").read_text(encoding="utf-8"))
    rows = [json.loads(ln) for ln in (d / "results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    return run, [r for r in rows if not r.get("blind")]


def compare(run_dirs):
    loaded = [_load(d) for d in run_dirs]
    keys = [[m["key"] for m in run["models"]] for run, _ in loaded]
    shared = [k for k in keys[0] if all(k in ks for ks in keys)]
    versions = [{c["key"]: c.get("version", 1) for c in run.get("categories", [])} for run, _ in loaded]
    common = set(versions[0]).intersection(*versions[1:])
    out = {"runs": [run.get("run_id", Path(d).name) for (run, _), d in zip(loaded, run_dirs)],
           "catalog_mismatch": sorted(c for c in common if len({v[c] for v in versions}) > 1), "models": []}
    for mk in shared:
        per_run = [{(r["category"], r["source"], r["sample_id"]): r.get("correct") for r in rows if r["model"] == mk}
                   for _, rows in loaded]
        kept = sorted(k for k in per_run[0] if all(pr.get(k) is not None for pr in per_run))
        acc = [sum(pr[k] is True for k in kept) / len(kept) if kept else 0.0 for pr in per_run]
        flips = [f"{c}/{s}/{i}" for c, s, i in kept if len({pr[(c, s, i)] for pr in per_run}) > 1]
        out["models"].append({"model": mk, "items": len(kept), "acc": acc, "spread_pts": (max(acc) - min(acc)) * 100,
                              "flips": len(flips), "flip_rate": len(flips) / len(kept) if kept else 0.0,
                              "flip_ids": sorted(flips)[:20]})
    return out


def text(result):
    lines = [f"Runs: {', '.join(result['runs'])}"]
    if result["catalog_mismatch"]:
        lines.append(f"WARNING catalog versions differ for: {', '.join(result['catalog_mismatch'])}")
    lines.append(f"{'model':<20} {'items':>6}  {'accuracy per run':<40} {'spread':>9}  flips")
    for m in result["models"]:
        acc = " / ".join(f"{a * 100:.1f}%" for a in m["acc"])
        lines.append(f"{m['model']:<20} {m['items']:>6}  {acc:<40} {m['spread_pts']:>5.1f} pts  "
                     f"{m['flips']} ({m['flip_rate'] * 100:.1f}%)")
    return "\n".join(lines)
