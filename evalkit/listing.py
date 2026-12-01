"""Machine-readable views of the registries: --list-json (menus for scripts and the /eval-lab skill) and
--estimate (time per length before anything is loaded). Rebuilt 2026-11-23: the original was lost when run.py was
reconstructed from the transcript replay (SPEC-linux-rebuild.md §4: the CLI contract is tests/test_evalkit.py).
"""
from . import __version__, catalog, config, models

GROUP_MAX = 4    # one multi-select question per group: at most 4 categories in it
DOUBLE = 40      # "double" = two quick passes' worth of items per category (the /eval-lab skill's Double option)


def category_groups():
    """catalog.CATEGORY_GROUPS as [{"group", "header", "categories"}] (the /eval-lab skill's menu questions; header is
    at most 12 characters); categories that no group lists still show up, in "Other" group(s) of at most GROUP_MAX."""
    groups = [{"group": k, "header": label[:12], "categories": [c for c in keys if c in catalog.CATEGORIES]}
              for k, label, keys in catalog.CATEGORY_GROUPS]
    listed = {c for g in groups for c in g["categories"]}
    rest = [c for c in catalog.CATEGORIES if c not in listed]
    part = 0
    while rest:
        take, rest = rest[:GROUP_MAX], rest[GROUP_MAX:]
        groups.append({"group": "other" + (str(part) if part else ""), "header": "Other", "categories": take})
        part += 1
    return groups


def list_json():
    """Everything a script or skill needs to build the menus: models, categories (+ groups), lengths, results dir."""
    return {
        "evalkit": __version__,
        "models": [{"key": m.key, "label": m.label, "measured_tps": m.measured_tps, "group": "MoE" if m.moe else "Dense",
                    "file": str(m.file), "exists": m.file.exists()} for m in models.MODELS],
        "categories": {c.key: {"label": c.label, "blurb": c.blurb,
                               "version": catalog.CATEGORY_VERSION.get(c.key, 1),
                               "sources": [{"key": s.key, "label": s.label, "sandbox": bool(s.sandbox)}
                                           for s in c.sources]}
                       for c in catalog.CATEGORIES.values()},
        "category_groups": category_groups(),
        "lengths": dict(catalog.LENGTHS, double=DOUBLE),
        "results_dir": config.get("results_dir"),
    }


def _pred(key, cats, n):
    from . import run as R          # here, not at import time: run imports this module inside main()
    return (R.estimate_min([key], cats, n) - R.estimate_min([key], [], n)) * 60


def _learned(model_keys, runs_dir=None):
    """Per-model ratio of measured wall time to run.estimate_min in past runs (1.0 when never run), and the
    categories each model has been timed on."""
    from . import run as R
    import json
    from pathlib import Path
    pred = _pred

    wall, guess, seen = {}, {}, {}
    runs = Path(R.RUNS if runs_dir is None else runs_dir)
    if runs.is_dir():
        for folder in runs.iterdir():
            run_file = folder / "run.json"
            if not run_file.is_file():
                continue
            try:
                run = json.loads(run_file.read_text())
            except Exception:
                continue
            try:
                n = int(run["items_per_category"])
            except (KeyError, TypeError, ValueError):
                continue
            cats = [c.get("key") for c in run.get("categories", []) if c.get("key") in catalog.CATEGORIES]
            for m in run.get("models", []):
                key = m.get("key")
                if key not in models.BY_KEY or "error" in m or m.get("remote"):    # a pod's speed is not this PC's
                    continue
                wall_s = m.get("wall_s")
                if not isinstance(wall_s, (int, float)) or wall_s <= 0:
                    continue
                wall[key] = wall.get(key, 0.0) + wall_s
                guess[key] = guess.get(key, 0.0) + pred(key, cats, n)
                seen.setdefault(key, set()).update(cats)
    return {k: (wall[k] / guess[k]) if guess.get(k, 0) > 0 else 1.0 for k in model_keys}, seen


def estimate_minutes(model_keys, category_keys, n, runs_dir=None, ratio=None):
    """Calibrated minutes for one length (the Plan line and --estimate use this same number since 2.4.0)."""
    from . import run as R
    ratio = ratio or _learned(model_keys, runs_dir)[0]
    return sum(R.estimate_min([k], [], n) * 60 + ratio[k] * _pred(k, category_keys, n) for k in model_keys) / 60


def estimate_json(model_keys, category_keys, runs_dir=None):
    """Minutes and a human-readable time per length tier, from run.estimate_min with per-model timing ratios learned from past runs in runs_dir."""
    ratio, seen = _learned(model_keys, runs_dir)
    lengths = [(k, catalog.LENGTHS[k]) for k in ("quick", "standard", "full")]
    lengths.append(("double", DOUBLE))
    out = {}
    for name, n in lengths:
        mins = estimate_minutes(model_keys, category_keys, n, ratio=ratio)
        out[name] = {"items_per_category": n, "questions": len(model_keys) * len(category_keys) * n,
                     "minutes": round(mins, 1), "human": human_min(mins)}
    measured = sum(1 for k in model_keys for ck in category_keys if ck in seen.get(k, set()))
    return {"models": list(model_keys), "categories": list(category_keys), "lengths": out,
            "measured_pairs": measured, "total_pairs": len(model_keys) * len(category_keys)}


def human_min(mins):
    m = max(int(round(mins)), 0)
    if m < 1:
        return "under a minute"
    if m < 60:
        return f"{m} min"
    h, r = divmod(m, 60)
    return f"{h} h {r} min" if r else f"{h} h"
