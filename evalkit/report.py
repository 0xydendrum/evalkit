import json
import math
import html
import re
import itertools
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any, Union

from . import stats

def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denominator = 1 + z*z/n
    centre = (p + z*z/(2*n)) / denominator
    spread = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / denominator
    return (centre - spread, centre + spread)

def nCr(n: int, r: int) -> int:
    if r < 0 or r > n:
        return 0
    if r == 0 or r == n:
        return 1
    if r > n // 2:
        r = n - r
    res = 1
    for i in range(r):
        res = res * (n - i) // (i + 1)
    return res

def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    min_bc = min(b, c)
    total = sum(nCr(n, i) for i in range(min_bc + 1))
    p = 2 * total / (2**n)
    return min(1.0, p)

def load(run_dir: Union[str, Path]) -> Tuple[Dict, List[Dict]]:
    run_dir = Path(run_dir)
    with open(run_dir / "run.json", "r", encoding="utf-8") as f:
        run = json.load(f)
    rows = []
    with open(run_dir / "results.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return run, rows

def summarize(run: Dict, rows: List[Dict]) -> Dict:
    rows = [r for r in rows if not r.get("blind")]      # blind-probe rows (question hidden) never enter a score
    models = run["models"]
    categories = run["categories"]
    sources = run["sources"]
    palette = run["palette"]
    
    model_keys = [m["key"] for m in models]
    model_idx = {k: i for i, k in enumerate(model_keys)}
    
    # Initialize metrics structures using category keys, not labels
    model_cat_metrics = {}
    for m_key in model_keys:
        model_cat_metrics[m_key] = {}
        for cat in categories:
            cat_key = cat["key"]
            model_cat_metrics[m_key][cat_key] = {"n": 0, "k": 0, "errors": 0, "wilson_lo": 0.0, "wilson_hi": 0.0}
    
    model_overall = {m_key: {"n": 0, "k": 0, "total_tokens": 0, "wall_s": 0.0} for m_key in model_keys}
    
    model_src_metrics = {m_key: {} for m_key in model_keys}
    for m_key in model_keys:
        model_src_metrics[m_key] = {}
        for src_key, src_label in sources.items():
            model_src_metrics[m_key][src_key] = {"n": 0, "k": 0}
            
    model_cat_errors = {m_key: {cat["key"]: 0 for cat in categories} for m_key in model_keys}
    model_err_kinds = {m_key: {} for m_key in model_keys}    # 2.4.0: server / sandbox / grader / other
    
    for row in rows:
        m_key = row["model"]
        if m_key not in model_keys:
            continue
        cat_key = row["category"]
        src_key = row["source"]
        sid = row["sample_id"]
        
        is_correct = row.get("correct")
        tokens = row.get("output_tokens", 0)
        
        # Update category metrics
        mc = model_cat_metrics[m_key][cat_key]
        if is_correct is not None:
            mc["n"] += 1
            if is_correct:
                mc["k"] += 1
        else:
            mc["errors"] += 1
            model_cat_errors[m_key][cat_key] += 1
            ek = row.get("error_kind") or "unrecorded"      # runs before 2.4.0 have no error_kind
            model_err_kinds[m_key][ek] = model_err_kinds[m_key].get(ek, 0) + 1
        
        # Update overall metrics
        mo = model_overall[m_key]
        if is_correct is not None:
            mo["n"] += 1
            if is_correct:
                mo["k"] += 1
        mo["total_tokens"] += tokens
        
        # Update source metrics
        ms = model_src_metrics[m_key].setdefault(src_key, {"n": 0, "k": 0})   # source missing from run.json
        if is_correct is not None:
            ms["n"] += 1
            if is_correct:
                ms["k"] += 1
                
    # Compute Wilson intervals for category metrics
    for m_key in model_keys:
        for cat_key, mc in model_cat_metrics[m_key].items():
            if mc["n"] > 0:
                lo, hi = wilson(mc["k"], mc["n"])
                mc["wilson_lo"] = lo
                mc["wilson_hi"] = hi
            else:
                mc["wilson_lo"] = 0.0
                mc["wilson_hi"] = 0.0
                
    # Compute overall metrics
    for m_key in model_keys:
        mo = model_overall[m_key]
        if mo["n"] > 0:
            lo, hi = wilson(mo["k"], mo["n"])
            mo["wilson_lo"] = lo
            mo["wilson_hi"] = hi
            mo["accuracy"] = mo["k"] / mo["n"]
            mo["mean_tokens"] = mo["total_tokens"] / mo["n"]
            mo["tokens_per_correct"] = mo["total_tokens"] / mo["k"] if mo["k"] > 0 else None
        else:
            mo["wilson_lo"] = 0.0
            mo["wilson_hi"] = 0.0
            mo["accuracy"] = 0.0
            mo["mean_tokens"] = 0.0
            mo["tokens_per_correct"] = None
            
        for m in models:
            if m["key"] == m_key:
                mo["wall_s"] = m.get("wall_s", 0.0)
                break
        if mo["wall_s"] and mo["wall_s"] > 0:
            mo["throughput"] = mo["total_tokens"] / mo["wall_s"]
        else:
            mo["throughput"] = None
            
    # Prepare pairwise comparison data
    # Group items by (category, source, sample_id)
    item_groups = {}
    for row in rows:
        m_key = row["model"]
        if m_key not in model_keys:
            continue
        cat_key = row["category"]
        src_key = row["source"]
        sid = row["sample_id"]
        
        group_key = (cat_key, src_key, sid)
        if group_key not in item_groups:
            item_groups[group_key] = {}
        item_groups[group_key][m_key] = {
            "correct": row.get("correct"),
            "output_tokens": row.get("output_tokens", 0),
            "input_tokens": row.get("input_tokens", 0),
            "time_s": row.get("time_s", 0.0),
            "error_msg": row.get("error")
        }
        
    pairwise_results = []
    pairwise_by_category = {c["key"]: [] for c in categories}   # rule book 4.5: same score, different items
    counts = ("both_right", "only_a", "only_b", "both_wrong")

    def pair_entry(m1, m2, cnt):
        shared, b, c = sum(cnt[k] for k in counts), cnt["only_a"], cnt["only_b"]
        return {"m1": m1, "m2": m2, "shared": shared, "b": b, "c": c,
                "diff": (b - c) / shared if shared else 0.0, "p": mcnemar_p(b, c)}

    for i, m1_key in enumerate(model_keys):
        for j, m2_key in enumerate(model_keys):
            if i >= j:
                continue
            per_cat = {}
            for (cat_key, src_key, sid), models_in_group in item_groups.items():
                d1, d2 = models_in_group.get(m1_key), models_in_group.get(m2_key)
                if d1 is None or d2 is None or d1["correct"] is None or d2["correct"] is None:
                    continue
                pc = per_cat.setdefault(cat_key, {**{k: 0 for k in counts}, "ids_only_a": [], "ids_only_b": []})
                k = ("both_right" if d2["correct"] else "only_a") if d1["correct"] else ("only_b" if d2["correct"] else "both_wrong")
                pc[k] += 1
                if k in ("only_a", "only_b"):
                    pc["ids_" + k].append(f"{cat_key}/{src_key}/{sid}")
            for cat_key in pairwise_by_category:
                pc = per_cat.get(cat_key)
                if pc is None:
                    pc = {k: 0 for k in counts} | {"ids_only_a": [], "ids_only_b": []}
                pairwise_by_category[cat_key].append(pair_entry(m1_key, m2_key, pc) | pc)
            pairwise_results.append(pair_entry(m1_key, m2_key, {k: sum(pc[k] for pc in per_cat.values()) for k in counts}))

    # Enrich pairwise_results with Holm, CI, items needed, resolved
    _holm_vals = stats.holm([r["p"] for r in pairwise_results])
    for _idx, _entry in enumerate(pairwise_results):
        _entry["p_holm"] = _holm_vals[_idx]
        _m1, _m2 = _entry["m1"], _entry["m2"]
        _boot_pairs = []
        for (_ck, _sk, _sid), _mig in item_groups.items():
            _d1 = _mig.get(_m1)
            _d2 = _mig.get(_m2)
            if _d1 is None or _d2 is None or _d1["correct"] is None or _d2["correct"] is None:
                continue
            _boot_pairs.append((_d1["correct"], _d2["correct"], _sk))
        # with few sources a cluster bootstrap collapses (1 source: zero width) or runs narrow, so below 10 sources
        # resample items instead (Fable review 2026-12-01: CI excluded 0 in 37% of null cases at 2 sources)
        _entry["ci_unit"] = "source" if len({p[2] for p in _boot_pairs}) >= 10 else "item"
        if _entry["ci_unit"] == "item":
            _boot_pairs = [(a, b, i) for i, (a, b, _c) in enumerate(_boot_pairs)]
        _lo, _hi = stats.paired_bootstrap_diff(_boot_pairs)
        _entry["ci"] = (_lo, _hi)
        _entry["needed"] = stats.items_needed(_entry["b"], _entry["c"], _entry["shared"])
        _entry["resolved"] = stats.resolved(_entry["p_holm"], _lo, _hi)

    # Find top model
    top_model_key = None
    max_acc = -1.0
    for m_key in model_keys:
        if model_overall[m_key]["accuracy"] > max_acc:
            max_acc = model_overall[m_key]["accuracy"]
            top_model_key = m_key
            
    total_rows = len(rows)
    total_tokens = sum(mo["total_tokens"] for mo in model_overall.values())
    total_wall_s = sum(mo["wall_s"] for mo in model_overall.values())
    
    result = {
        "run": run,
        "models": models,
        "categories": categories,
        "sources": sources,
        "model_keys": model_keys,
        "model_cat_metrics": model_cat_metrics,
        "model_overall": model_overall,
        "model_src_metrics": model_src_metrics,
        "model_cat_errors": model_cat_errors,
        "model_err_kinds": model_err_kinds,
        "pairwise_results": pairwise_results,
        "pairwise_by_category": pairwise_by_category,
        "top_model_key": top_model_key,
        "total_rows": total_rows,
        "total_tokens": total_tokens,
        "total_wall_s": total_wall_s
    }
    return result

def format_number(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n/1_000_000_000:.1f}B"
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n/1_000:.1f}K"
    return str(n)

def format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)} sec"
    if seconds < 3600:
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m} min {s} sec"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    return f"{h} h {m} min"

def render(run_dir: Union[str, Path]) -> Path:
    run_dir = Path(run_dir)
    run, rows = load(run_dir)
    data = summarize(run, rows)
    blind_rows = [r for r in rows if r.get("blind")]
    rows = [r for r in rows if not r.get("blind")]
    
    models = data["models"]
    categories = data["categories"]
    sources = data["sources"]
    palette = data["run"]["palette"]
    model_keys = data["model_keys"]
    
    html_parts = []
    
    html_parts.append(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Eval Report</title>
<style>
:root {{
    --surface: {palette["light"]["surface"]};
    --ink: #1d1d1b;
    --ink2: #4a4a46;
    --muted: #6b6b66;
    --grid: #e6e6e1;
    --card: #ffffff;
}}
@media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
        --surface: {palette["dark"]["surface"]};
        --ink: #ececea;
        --ink2: #c9c9c4;
        --muted: #a3a39d;
        --grid: #34342f;
        --card: #222220;
    }}
}}
:root[data-theme="dark"] {{
    --surface: {palette["dark"]["surface"]};
    --ink: #ececea;
    --ink2: #c9c9c4;
    --muted: #a3a39d;
    --grid: #34342f;
    --card: #222220;
}}
body {{
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    background: var(--surface);
    color: var(--ink);
    margin: 0;
    padding: 16px;
    max-width: 1100px;
    margin-left: auto;
    margin-right: auto;
    line-height: 1.5;
}}
h1 {{ margin-top: 0; font-size: 1.5rem; }}
.muted {{ color: var(--muted); font-size: 0.9rem; }}
.stat-row {{ display: flex; flex-wrap: wrap; gap: 16px; margin-bottom: 24px; }}
.stat-tile {{ background: var(--card); padding: 12px 16px; border-radius: 8px; box-shadow: 0 1px 2px rgba(0,0,0,0.05); flex: 1 1 200px; }}
.stat-label {{ font-size: 0.85rem; color: var(--muted); margin-bottom: 4px; }}
.stat-value {{ font-size: 1.2rem; font-weight: 600; }}
.stat-value.secondary {{ font-size: 0.9rem; color: var(--ink2); font-weight: 400; margin-top: 2px; }}
.legend-row {{ display: flex; flex-wrap: wrap; gap: 16px; margin-bottom: 24px; align-items: center; }}
.legend-item {{ display: flex; align-items: center; gap: 8px; }}
.swatch {{ width: 12px; height: 12px; border-radius: 4px; }}
.chart-container {{ background: var(--card); padding: 16px; border-radius: 8px; margin-bottom: 24px; box-shadow: 0 1px 2px rgba(0,0,0,0.05); }}
.chart-title {{ font-size: 1.1rem; font-weight: 600; margin-bottom: 12px; }}
svg {{ width: 100%; height: auto; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.9rem; }}
th, td {{ border: 1px solid var(--grid); padding: 6px 8px; text-align: left; }}
th {{ background: var(--card); font-weight: 600; }}
td {{ background: var(--surface); }}
.tabular-nums {{ font-variant-numeric: tabular-nums; }}
.details {{ margin-top: 8px; }}
details > summary {{ cursor: pointer; color: var(--ink2); font-weight: 500; }}
.tooltip {{ position: absolute; background: var(--card); border: 1px solid var(--grid); border-radius: 6px; padding: 6px 8px; font-size: 0.85rem; box-shadow: 0 2px 4px rgba(0,0,0,0.1); pointer-events: none; z-index: 1000; display: none; max-width: 300px; }}
.theme-toggle {{ position: fixed; top: 16px; right: 16px; background: var(--card); border: 1px solid var(--grid); border-radius: 6px; padding: 6px 10px; cursor: pointer; font-size: 0.85rem; color: var(--ink); }}
.section-title {{ font-size: 1.1rem; font-weight: 600; margin: 24px 0 12px 0; }}
.error-text {{ color: #d32f2f; }}
.cat-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 330px), 1fr)); gap: 16px; margin-bottom: 12px; }}
.cat-card {{ background: var(--card); border: 1px solid var(--grid); border-radius: 16px; padding: 14px 16px 12px;
             box-shadow: 0 1px 3px rgba(0,0,0,0.06); display: flex; flex-direction: column; min-width: 0; }}
.cat-head {{ display: flex; align-items: baseline; justify-content: space-between; gap: 8px; }}
.cat-head h3 {{ margin: 0; font-size: 1.05rem; }}
.cat-n {{ font-size: 0.8rem; color: var(--muted); white-space: nowrap; }}
.cat-blurb {{ margin: 4px 0 12px; font-size: 0.82rem; color: var(--muted); line-height: 1.4; }}
.same-score {{ font-size: .85rem; margin: 8px 0 0; color: var(--ink2); }}
#items {{ overflow-wrap: anywhere; }}
#items pre {{ white-space: pre-wrap; max-height: 24em; overflow: auto; }}
.cat-bars {{ display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px 10px; align-items: center; }}
.cat-model {{ font-size: 0.82rem; color: var(--ink2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.cat-track {{ grid-column: 1 / -1; position: relative; height: 10px; border-radius: 5px; background: var(--grid);
              cursor: default; margin-bottom: 8px; }}
.cat-track > span {{ pointer-events: none; }}
.cat-fill {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 5px; }}
.cat-ci {{ position: absolute; top: 50%; height: 0; border-top: 1px solid var(--ink2); }}
.cat-ci::before, .cat-ci::after {{ content: ""; position: absolute; top: -4px; height: 7px; border-left: 1px solid var(--ink2); }}
.cat-ci::before {{ left: 0; }}
.cat-ci::after {{ right: 0; }}
.cat-val {{ font-size: 0.82rem; text-align: right; white-space: nowrap; }}
.cat-val.best {{ font-weight: 700; }}
.cat-note {{ margin: 10px 0 0; font-size: 0.78rem; color: var(--muted); }}
.cat-src {{ margin-top: auto; padding-top: 10px; font-size: 0.82rem; }}
.cat-src table {{ font-size: 0.8rem; }}
.cat-src th, .cat-src td {{ padding: 3px 6px; }}
.cat-src-wrap {{ overflow-x: auto; }}
.table-wrap {{ overflow-x: auto; max-width: 100%; }}   /* every table scrolls in place instead of widening the page */
@media (max-width: 720px) {{
    .theme-toggle {{ position: static; float: right; margin: 0 0 8px 8px; }}
}}
</style>
</head>
<body>
<button class="theme-toggle" id="themeToggle">Toggle Theme</button>
<div id="tip" class="tooltip"></div>
<h1>Eval report</h1>
<p class="muted">
    Run ID: {html.escape(str(run.get("run_id", "N/A")))}, 
    Finished: {html.escape(str(run.get("finished", "N/A")))}, 
    Length: {html.escape(str(run.get("length", "N/A")))}, 
    Reasoning: {html.escape(str(run.get("reasoning", "N/A")))}, 
    Items per category: {html.escape(str(run.get("items_per_category", "N/A")))}
</p>

<div class="stat-row">
    <div class="stat-tile">
        <div class="stat-label">Top model</div>
        <div class="stat-value">{html.escape(f"{data['model_overall'][data['top_model_key']]['accuracy']*100:.1f}%") if data["top_model_key"] else ""}</div>
        <div class="stat-value secondary">{html.escape(data["models"][model_keys.index(data["top_model_key"])]["label"] if data["top_model_key"] else "N/A")}</div>
    </div>
    <div class="stat-tile">
        <div class="stat-label">Questions asked</div>
        <div class="stat-value">{html.escape(str(data["total_rows"]))}</div>
    </div>
    <div class="stat-tile">
        <div class="stat-label">Output tokens</div>
        <div class="stat-value">{html.escape(format_number(data["total_tokens"]))}</div>
    </div>
    <div class="stat-tile">
        <div class="stat-label">Wall time</div>
        <div class="stat-value">{html.escape(format_time(data["total_wall_s"]))}</div>
    </div>
</div>
""")
    
    if len(model_keys) >= 2:
        html_parts.append("<div class='legend-row'>")
        for i, m_key in enumerate(model_keys):
            color_var = f"--s{i}"
            label = html.escape(models[i]["label"])
            html_parts.append(f"""<div class="legend-item">
                <div class="swatch" style="background: var({color_var})"></div>
                <span>{label}</span>
            </div>""")
        html_parts.append("</div>")
    
    color_defs = ""
    for i, m_key in enumerate(model_keys):
        light_color = palette["light"]["colors"][i]
        dark_color = palette["dark"]["colors"][i]
        color_defs += f"""
        :root {{ --s{i}: {light_color}; }}
        @media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --s{i}: {dark_color}; }} }}
        :root[data-theme="dark"] {{ --s{i}: {dark_color}; }}"""
    
    html_parts.append(f"<style>{color_defs}</style>")
    
    html_parts.append(f"""
<div class="section-title">Accuracy by category</div>
{generate_category_cards(data, categories, sources, model_keys)}
<details><summary>Table view</summary>
<table>
    <thead><tr><th>Category</th>""" + "".join(f"<th>{html.escape(models[i]['label'])}</th>" for i in range(len(model_keys))) + """</tr></thead>
    <tbody>
""" + generate_category_table_rows(data, categories, model_keys) + """
    </tbody>
</table>
</details>
""")
    
    html_parts.append(f"""
<div class="chart-container">
    <div class="chart-title">Overall accuracy</div>
    {generate_overall_accuracy_svg(data, model_keys, models)}
</div>
<details><summary>Table view</summary>
<table>
    <thead><tr><th>Model</th><th>Correct</th><th>Total</th><th>Accuracy</th><th>95% CI</th></tr></thead>
    <tbody>
""" + generate_overall_accuracy_table(data, model_keys) + """
    </tbody>
</table>
</details>
""")
    
    html_parts.append(f"""
<div class="chart-container">
    <div class="chart-title">Output tokens per correct answer (lower is better)</div>
    {generate_tokens_per_correct_svg(data, model_keys)}
</div>
<details><summary>Table view</summary>
<table>
    <thead><tr><th>Model</th><th>Total Tokens</th><th>Correct</th><th>Per Correct</th></tr></thead>
    <tbody>
""" + generate_tokens_per_correct_table(data, model_keys) + """
    </tbody>
</table>
</details>
""")
    
    html_parts.append(f"""
<div class="chart-container">
    <div class="chart-title">Throughput (output tokens/sec)</div>
    {generate_throughput_svg(data, model_keys)}
</div>
<details><summary>Table view</summary>
<table>
    <thead><tr><th>Model</th><th>Total Tokens</th><th>Wall Time (s)</th><th>Throughput</th></tr></thead>
    <tbody>
""" + generate_throughput_table(data, model_keys) + """
    </tbody>
</table>
</details>
""")
    
    html_parts.append(f"""
<div class="section-title">By source</div>
<table>
    <thead><tr><th>Category</th><th>Source</th>""" + "".join(f"<th>{html.escape(models[i]['label'])}</th>" for i in range(len(model_keys))) + """</tr></thead>
    <tbody>
""" + generate_source_table(data, categories, sources, model_keys) + """
    </tbody>
</table>
""")
    
    html_parts.append(f"""
<div class="section-title">Model vs model</div>
<table>
    <thead><tr><th>Model A</th><th>Model B</th><th>Shared</th><th>A only right</th><th>B only right</th><th>Diff (pts)</th><th>p-value</th><th>Holm p</th><th>95% CI (pts)</th><th>Items to resolve</th><th>Verdict</th></tr></thead>
    <tbody>
""" + generate_pairwise_table(data, model_keys) + """
    </tbody>
</table>
<p class="muted">p &lt; 0.05 means the difference is unlikely to be chance on these items.</p>
""")
    
    if blind_rows:
        html_parts.append(generate_blind_section(blind_summary(blind_rows), items_blind_solved(blind_rows), {m["key"]: m["label"] for m in models}, sources))
    html_parts.append(generate_instrument_section(run.get("models", [])))
    
    # only categories where some model had an errored item (an 18-column table of zeros widened the page, DX audit
    # 2026-11-19); errored items are left out of every score
    err_cats = [c for c in categories if any(data["model_cat_errors"][mk][c["key"]] for mk in model_keys)]
    if err_cats:
        html_parts.append(f"""
<div class="section-title">Errors</div>
<p class="muted">Items that errored (no answer scored), by category; categories with none are left out. They are left out
of every score. "By kind" says whose failure it was: server (the request failed), sandbox (Docker), grader (the scorer
raised or gave no readable score), other.</p>
<table>
    <thead><tr><th>Model</th>""" + "".join(f"<th>{html.escape(cat['label'])}</th>" for cat in err_cats) + """<th>By kind</th></tr></thead>
    <tbody>
""" + generate_errors_table(data, model_keys, err_cats) + """
    </tbody>
</table>
""")
    else:
        html_parts.append('<div class="section-title">Errors</div>\n<p class="muted">No errors: every item got a scored answer.</p>')
    
    items_path = run_dir / "items.jsonl"        # full text sidecar (rule book 7.6); runs before 2026-11-25 have none
    items = [json.loads(ln) for ln in items_path.read_text(encoding="utf-8").splitlines() if ln.strip()] \
        if items_path.exists() else []
    html_parts.append(generate_item_index(data, rows, items))

    light_combos = ", ".join(str(x) for x in palette["light"]["wada_combinations"])
    dark_combos = ", ".join(str(x) for x in palette["dark"]["wada_combinations"])
    light_names = ", ".join(palette["light"]["names"])
    dark_names = ", ".join(palette["dark"]["names"])
    
    html_parts.append(f"""
<div class="section-title">Method</div>
<p>Accuracy is computed as correct / scored items. 95% confidence intervals are computed using the Wilson score interval. Items with errors (correct=null) are excluded from accuracy calculations.</p>
<p>Every model was evaluated on the identical set of items.</p>
<p>Series colours: Sanzo Wada, A Dictionary of Color Combinations (1933), combinations #{light_combos} (light) and #{dark_combos} (dark): {light_names} (light) and {dark_names} (dark). Checked for colour-blind separation, lightness and contrast.</p>
<script>
document.getElementById('themeToggle').addEventListener('click', () => {{
    const root = document.documentElement;
    const current = root.dataset.theme;
    if (current === 'light') {{
        root.dataset.theme = 'dark';
    }} else if (current === 'dark') {{
        delete root.dataset.theme;
    }} else {{
        root.dataset.theme = 'light';
    }}
}});

const tip = document.getElementById('tip');
document.addEventListener('mouseover', (e) => {{
    if (e.target.hasAttribute('data-tip')) {{
        const text = e.target.getAttribute('data-tip');
        tip.textContent = text;
        tip.style.display = 'block';
        tip.style.left = (e.pageX + 10) + 'px';
        tip.style.top = (e.pageY + 10) + 'px';
    }}
}});
document.addEventListener('mouseout', (e) => {{
    if (e.target.hasAttribute('data-tip')) {{
        tip.style.display = 'none';
    }}
}});
document.addEventListener('focusin', (e) => {{
    if (e.target.hasAttribute('data-tip')) {{
        const text = e.target.getAttribute('data-tip');
        tip.textContent = text;
        tip.style.display = 'block';
        tip.style.left = (e.target.getBoundingClientRect().left + window.scrollX + 10) + 'px';
        tip.style.top = (e.target.getBoundingClientRect().top + window.scrollY + 10) + 'px';
    }}
}});
document.addEventListener('focusout', (e) => {{
    if (e.target.hasAttribute('data-tip')) {{
        tip.style.display = 'none';
    }}
}});
</script>
</body>
</html>
""")
    
    output_path = run_dir / "report.html"
    page = "".join(html_parts).replace("<table>", '<div class="table-wrap"><table>').replace("</table>", "</table></div>")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(page)
    return output_path

def generate_category_table_rows(data, categories, model_keys):
    rows = []
    for cat in categories:
        cat_label = cat["label"]
        row_html = f"""<tr><td>{html.escape(cat_label)}</td>"""
        for m_key in model_keys:
            metrics = data["model_cat_metrics"][m_key][cat["key"]]
            n = metrics["n"]
            k = metrics["k"]
            acc = k / n * 100 if n > 0 else 0.0
            row_html += f"""<td class="tabular-nums">{k}/{n} ({acc:.1f}%)</td>"""
        row_html += "</tr>"
        rows.append(row_html)
    return "\n".join(rows)

def generate_overall_accuracy_table(data, model_keys):
    rows = []
    for i, m_key in enumerate(model_keys):
        mo = data["model_overall"][m_key]
        acc = mo["accuracy"] * 100
        lo, hi = mo["wilson_lo"], mo["wilson_hi"]
        rows.append(f"""<tr><td>{html.escape(data['models'][i]['label'])}</td><td class="tabular-nums">{mo['k']}</td><td class="tabular-nums">{mo['n']}</td><td class="tabular-nums">{acc:.1f}%</td><td class="tabular-nums">{lo*100:.1f}–{hi*100:.1f}%</td></tr>""")
    return "\n".join(rows)

def generate_tokens_per_correct_table(data, model_keys):
    rows = []
    for i, m_key in enumerate(model_keys):
        mo = data["model_overall"][m_key]
        val = mo["tokens_per_correct"]
        val_str = f"{val:.1f}" if val is not None else "N/A"
        rows.append(f"""<tr><td>{html.escape(data['models'][i]['label'])}</td><td class="tabular-nums">{mo['total_tokens']}</td><td class="tabular-nums">{mo['k']}</td><td class="tabular-nums">{val_str}</td></tr>""")
    return "\n".join(rows)

def generate_throughput_table(data, model_keys):
    rows = []
    for i, m_key in enumerate(model_keys):
        mo = data["model_overall"][m_key]
        val = mo["throughput"]
        val_str = f"{val:.1f}" if val is not None else "N/A"
        wall_s = mo["wall_s"]
        wall_s_str = f"{wall_s:.1f}" if wall_s > 0 else "N/A"
        rows.append(f"""<tr><td>{html.escape(data['models'][i]['label'])}</td><td class="tabular-nums">{mo['total_tokens']}</td><td class="tabular-nums">{wall_s_str}</td><td class="tabular-nums">{val_str}</td></tr>""")
    return "\n".join(rows)

def generate_source_table(data, categories, sources, model_keys):
    # each category lists only its own sources (2026-11-19 fix: it used to list every source under every category,
    # repeating the same numbers, because model_src_metrics is keyed by source alone)
    from . import catalog
    rows = []

    for cat in categories:
        cat_label = cat["label"]
        own = [s.key for s in catalog.CATEGORIES[cat["key"]].sources] if cat["key"] in catalog.CATEGORIES else []
        for src_key, src_label in ((k, sources[k]) for k in own if k in sources):
            row_html = f"""<tr><td>{html.escape(cat_label)}</td><td>{html.escape(src_label)}</td>"""
            for m_key in model_keys:
                ms = data["model_src_metrics"][m_key][src_key]
                n = ms["n"]
                k = ms["k"]
                acc = k / n * 100 if n > 0 else 0.0
                row_html += f"""<td class="tabular-nums">{k}/{n} ({acc:.1f}%)</td>"""
            row_html += "</tr>"
            rows.append(row_html)
    return "\n".join(rows)

def generate_pairwise_table(data, model_keys):
    rows = []
    for res in data["pairwise_results"]:
        m1_key = res["m1"]
        m2_key = res["m2"]
        i1 = model_keys.index(m1_key)
        i2 = model_keys.index(m2_key)
        diff_pts = res["diff"] * 100
        p_val = res["p"]
        p_holm = res["p_holm"]
        _lo, _hi = res["ci"]
        _ci_str = f"{_lo*100:+.1f} to {_hi*100:+.1f}" + (" (items)" if res.get("ci_unit") == "item" else "")
        _needed_str = str(res["needed"]) if res["needed"] is not None else "-"
        _verdict = "resolved" if res["resolved"] else "unresolved"
        rows.append(f"""<tr><td>{html.escape(data['models'][i1]['label'])}</td><td>{html.escape(data['models'][i2]['label'])}</td><td class="tabular-nums">{res['shared']}</td><td class="tabular-nums">{res['b']}</td><td class="tabular-nums">{res['c']}</td><td class="tabular-nums">{diff_pts:.1f}</td><td class="tabular-nums">{p_val:.3g}</td><td class="tabular-nums">{p_holm:.3g}</td><td class="tabular-nums">{_ci_str}</td><td class="tabular-nums">{_needed_str}</td><td>{_verdict}</td></tr>""")
    return "\n".join(rows)

def generate_errors_table(data, model_keys, categories):
    rows = []
    has_errors = False          # over ALL models (2026-11-19 fix: it was reset per model, so the last one decided)
    for i, m_key in enumerate(model_keys):
        row_html = f"""<tr><td>{html.escape(data['models'][i]['label'])}</td>"""
        for cat in categories:
            cat_label = cat["label"]
            count = data["model_cat_errors"][m_key][cat["key"]]
            if count > 0:
                has_errors = True
            row_html += f"""<td class="tabular-nums">{count}</td>"""
        kinds = data.get("model_err_kinds", {}).get(m_key, {})
        row_html += f"""<td>{html.escape(", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) or "-")}</td>"""
        row_html += "</tr>"
        rows.append(row_html)
    if not has_errors:
        return "<tr><td colspan='100%'>No errors.</td></tr>"
    return "\n".join(rows)





def _hbar_path(x, y, w, h, r=4):
    """Bar with a square left end (baseline) and a rounded right end (data end)."""
    r = min(r, h / 2, w)
    return (f"M {x:.1f} {y:.1f} L {x + w - r:.1f} {y:.1f} Q {x + w:.1f} {y:.1f} {x + w:.1f} {y + r:.1f} "
            f"L {x + w:.1f} {y + h - r:.1f} Q {x + w:.1f} {y + h:.1f} {x + w - r:.1f} {y + h:.1f} L {x:.1f} {y + h:.1f} Z")


def hbar_svg(items, width=800, vmax=None):
    """items: dicts with slot, label, value, text, tip and optional lo/hi (same units as value).
    Returns a complete <svg> sized to its rows."""
    if not items:
        return "<p class='muted'>Not measured.</p>"
    bar_h, gap, top, bottom = 20, 12, 8, 8
    left = max(120, min(340, 7.2 * max(len(i["label"]) for i in items) + 16))
    right = 8 + 8 * max(len(i["text"]) for i in items) + 8
    vmax = vmax or max(max(i["value"], i.get("hi") or 0) for i in items) or 1   # fixed scale when given (accuracy: 100)
    plot_w = width - left - right
    height = top + len(items) * (bar_h + gap) - gap + bottom
    out = [f'<svg viewBox="0 0 {width} {height:.0f}" width="100%" role="img">']
    for n, it in enumerate(items):
        y = top + n * (bar_h + gap)
        w = max(1.0, it["value"] / vmax * plot_w)
        cy = y + bar_h / 2
        out.append(f'<text x="{left - 10:.1f}" y="{cy + 4:.1f}" text-anchor="end" fill="var(--ink2)" '
                   f'font-size="11">{html.escape(it["label"])}</text>')
        out.append(f'<path d="{_hbar_path(left, y, w, bar_h)}" fill="var(--s{it["slot"]})" tabindex="0" '
                   f'data-tip="{html.escape(it["tip"], quote=True)}"/>')
        end = left + w
        if it.get("lo") is not None and it.get("hi") is not None:
            x1, x2 = left + it["lo"] / vmax * plot_w, left + it["hi"] / vmax * plot_w
            out.append(f'<line x1="{x1:.1f}" y1="{cy:.1f}" x2="{x2:.1f}" y2="{cy:.1f}" stroke="var(--ink2)" stroke-width="1"/>'
                       f'<line x1="{x1:.1f}" y1="{cy - 4:.1f}" x2="{x1:.1f}" y2="{cy + 4:.1f}" stroke="var(--ink2)" stroke-width="1"/>'
                       f'<line x1="{x2:.1f}" y1="{cy - 4:.1f}" x2="{x2:.1f}" y2="{cy + 4:.1f}" stroke="var(--ink2)" stroke-width="1"/>')
            end = max(end, x2)
        out.append(f'<text x="{end + 6:.1f}" y="{cy + 4:.1f}" fill="var(--ink)" font-size="11">{html.escape(it["text"])}</text>')
    out.append("</svg>")
    return "\n".join(out)


def short_label(label):
    """'Qwen3.5 35B-A3B UD-IQ4_XS (MoE) · 16 at once' -> 'Qwen3.5 35B-A3B (MoE)'; the full label stays in tooltips."""
    s = re.split(r" · | \+ ", label)[0]
    return re.sub(r"\s+([A-Z]{2}-)?I?Q\d\w*", "", s).strip()       # UD-/AD- quant prefixes too


def _trunc(s, limit=4000):
    s = s if isinstance(s, str) else str(s)
    if len(s) <= limit:
        return html.escape(s)
    return html.escape(s[:limit]) + " … (truncated; full text in items.jsonl)"


def same_score_strip(data, ck, model_keys):
    from . import catalog
    entries = data["pairwise_by_category"].get(ck, [])
    if not entries:
        return ""
    own = [s.key for s in catalog.CATEGORIES[ck].sources] if ck in catalog.CATEGORIES else []
    sources = data["sources"]
    idx_href = f'#idx-{html.escape(ck, quote=True)}'
    divs = []
    for e in entries:
        if e.get("shared", 0) <= 0:
            continue
        i = model_keys.index(e["m1"])
        j = model_keys.index(e["m2"])
        A = data["models"][i]["label"]
        B = data["models"][j]["label"]
        mt1 = data["model_cat_metrics"][e["m1"]][ck]
        mt2 = data["model_cat_metrics"][e["m2"]][ck]
        same_k = mt1["k"] == mt2["k"] and mt1["n"] == mt2["n"]
        overlap = mt1["wilson_lo"] <= mt2["wilson_hi"] and mt2["wilson_lo"] <= mt1["wilson_hi"]
        if not (same_k or (overlap and (e.get("p") or 0) >= 0.05)):
            continue
        p = e.get("p", 0.0) or 0.0
        parts = (f'<b>Same score, different items</b> {html.escape(A)} vs {html.escape(B)}: '
                 f'<a href="{idx_href}">both right {e["both_right"]}</a> · '
                 f'<a href="{idx_href}">only {html.escape(A)} {e["only_a"]}</a> · '
                 f'<a href="{idx_href}">only {html.escape(B)} {e["only_b"]}</a> · '
                 f'<a href="{idx_href}">both wrong {e["both_wrong"]}</a> '
                 f'(McNemar p = {p:.2f})')
        diffs = []
        for sk in own:
            if sk not in sources:
                continue
            ms1 = data["model_src_metrics"][e["m1"]].get(sk)
            ms2 = data["model_src_metrics"][e["m2"]].get(sk)
            if not ms1 or not ms2 or ms1["n"] <= 0 or ms2["n"] <= 0:
                continue
            d = abs(ms1["k"] / ms1["n"] - ms2["k"] / ms2["n"])
            if d <= 0:
                continue
            diffs.append((d, sk, ms1, ms2))
        diffs.sort(key=lambda t: -t[0])
        if diffs:
            extra = "; differ most on: " + ", ".join(
                f'{html.escape(sources[sk])} ({html.escape(A)} {ms1["k"]}/{ms1["n"]}, {html.escape(B)} {ms2["k"]}/{ms2["n"]})'
                for _, sk, ms1, ms2 in diffs[:2])
            parts += extra
        divs.append(f'<div class="same-score">{parts}</div>')
    return "".join(divs)


def generate_item_index(data, rows, items):
    """Rule book 7.2: every item grouped category > source, one glyph per model; full text from items.jsonl if any."""
    model_keys = data["model_keys"]
    model_index = {mk: i for i, mk in enumerate(model_keys)}
    cat_keys = {c["key"] for c in data["categories"]}
    by_item = {}
    for r in rows:
        ck = r.get("category")
        if ck not in cat_keys:
            continue
        sid = str(r.get("sample_id"))
        by_item.setdefault((ck, r.get("source"), sid), {})[r.get("model")] = r
    items_by_key = {}
    for it in items:
        items_by_key.setdefault((it.get("category"), it.get("source"), str(it.get("sample_id"))), {})[it.get("model")] = it
    out = ['<section id="items"><div class="section-title">Items</div>'
           f'<p class="muted">{len(by_item)} items across {len(cat_keys)} categories. Glyphs: ✓ correct, ✗ incorrect, ⏱ timeout, ! no answer, – no row.</p>']
    for cat in data["categories"]:
        ck = cat["key"]
        cat_entries = [(sk, sid) for (k, sk, sid) in by_item if k == ck]
        if not cat_entries:
            continue
        out.append(f'<details id="idx-{html.escape(ck, quote=True)}"><summary>{html.escape(cat["label"])} ({len(cat_entries)})</summary>')
        srcs = sorted({sk for (sk, _) in cat_entries})
        for sk in srcs:
            sids = sorted(sid for (s, sid) in cat_entries if s == sk)
            out.append(f'<details><summary>{html.escape(data["sources"].get(sk, sk))} ({len(sids)})</summary>')
            for sid in sids:
                model_rows = by_item[(ck, sk, sid)]
                anchor = "src-" + re.sub(r"[^A-Za-z0-9_-]+", "-", f"{ck}-{sk}-{sid}")
                out.append(f'<details id="{html.escape(anchor, quote=True)}"><summary><code>{html.escape(f"{ck}/{sk}/{sid}")}</code> ')
                for mk in model_keys:
                    r = model_rows.get(mk)
                    label = data["models"][model_index[mk]]["label"]
                    if r is None:
                        out.append('<span title="' + html.escape(label + ": no row", quote=True) + '">–</span>')
                        continue
                    c = r.get("correct")
                    err = (r.get("error") or "").lower()
                    if c is True:
                        g, v = "✓", "correct"
                    elif c is False:
                        g, v = "✗", "incorrect"
                    elif "timeout" in err:
                        g, v = "⏱", "timeout"
                    elif c is None:
                        g, v = "!", "no answer"
                    else:
                        g, v = "–", "no row"
                    out.append('<span title="' + html.escape(label + ": " + v, quote=True) + '">' + g + '</span>')
                out.append("</summary>")
                its = items_by_key.get((ck, sk, sid))
                if its:
                    it = next(iter(its.values()))          # prompt, choices and target are the same for every model
                    parts = []
                    prompt = it.get("prompt")
                    if prompt is not None:
                        parts.append(f'<pre>{_trunc(str(prompt))}</pre>')
                    choices = it.get("choices")
                    if choices:
                        parts.append('<ul>' + ''.join(f'<li>{html.escape(str(x))}</li>' for x in choices) + '</ul>')
                    target = it.get("target")
                    if target is not None:
                        t = ", ".join(str(x) for x in target) if isinstance(target, list) else str(target)
                        parts.append(f'<p><b>Target:</b> {html.escape(t)}</p>')
                    for mk in model_keys:
                        r = its.get(mk)
                        if not r:
                            continue
                        label = data["models"][model_index[mk]]["label"]
                        answer = r.get("answer")
                        reason = r.get("grader_reason")
                        retry = r.get("retry")
                        output = r.get("output")
                        bits = [f'<p><b>{html.escape(label)}</b>{" (retry)" if retry else ""}</p>']
                        if answer is not None:
                            bits.append(f'<p>Answer: {html.escape(str(answer))}</p>')
                        if reason:
                            bits.append(f'<p>Grader: {html.escape(str(reason))}</p>')
                        if output is not None:
                            bits.append(f'<pre>{_trunc(str(output))}</pre>')
                        parts.append("<div class='item-body'>" + ''.join(bits) + '</div>')
                    out.append("".join(parts))
                out.append('</details>')
            out.append('</details>')
        out.append('</details>')
    out.append('</section>')
    return "".join(out)


def generate_category_cards(data, categories, sources, model_keys):
    """One card ("bubble") per category: a bar per model on a fixed 0-100% scale with its 95% CI, the best score in
    bold, errors noted, and the category's own sources in a fold-out table."""
    from . import catalog
    cards = []
    for cat in categories:
        ck = cat["key"]
        mets = [data["model_cat_metrics"][mk][ck] for mk in model_keys]
        accs = [m["k"] / m["n"] if m["n"] else None for m in mets]
        scored = [a for a in accs if a is not None]
        best = max(scored) if len(scored) > 1 else None
        ns = sorted({m["n"] for m in mets})
        n_text = (f"{ns[0]} per model" if len(ns) == 1 else f"{ns[0]}–{ns[-1]} per model") if ns else ""
        rows = []
        for i, (mk, mt, acc) in enumerate(zip(model_keys, mets, accs)):
            full = data["models"][i]["label"]
            if acc is None:
                rows.append(f'<span class="cat-model" title="{html.escape(full, quote=True)}">{html.escape(short_label(full))}</span>'
                            f'<span class="cat-val muted">n/a</span><span class="cat-track"></span>')
                continue
            lo, hi = mt["wilson_lo"] * 100, mt["wilson_hi"] * 100
            tip = f"{full} · {cat['label']}: {mt['k']}/{mt['n']} correct ({acc * 100:.1f}%, 95% CI {lo:.1f}–{hi:.1f}%)"
            rows.append(
                f'<span class="cat-model" title="{html.escape(full, quote=True)}">'
                f'<span class="swatch" style="display:inline-block;vertical-align:-1px;margin-right:6px;background:var(--s{i})"></span>'
                f'{html.escape(short_label(full))}</span>'
                f'<span class="cat-val tabular-nums{" best" if best is not None and acc == best else ""}">'
                f'{mt["k"]}/{mt["n"]} · {acc * 100:.0f}%</span>'
                f'<span class="cat-track" tabindex="0" data-tip="{html.escape(tip, quote=True)}">'
                f'<span class="cat-fill" style="width:{max(acc * 100, 0.8):.1f}%;background:var(--s{i})"></span>'
                f'<span class="cat-ci" style="left:{lo:.1f}%;width:{max(hi - lo, 0.5):.1f}%"></span></span>')
        errs = sum(m["errors"] for m in mets)
        note = (f'<p class="cat-note">{errs} item{"s" if errs != 1 else ""} errored across models '
                f'(left out of the scores).</p>') if errs else ""
        own = [s.key for s in catalog.CATEGORIES[ck].sources] if ck in catalog.CATEGORIES else []
        src_rows = []
        for sk in (k for k in own if k in sources):
            cells = []
            for mk in model_keys:
                ms = data["model_src_metrics"][mk][sk]
                cells.append(f'<td class="tabular-nums">{ms["k"]}/{ms["n"]}</td>' if ms["n"] else '<td class="muted">–</td>')
            src_rows.append(f"<tr><td>{html.escape(sources[sk])}</td>{''.join(cells)}</tr>")
        src = ""
        if src_rows:
            head = "".join(f'<th title="{html.escape(data["models"][i]["label"], quote=True)}">'
                           f'{html.escape(short_label(data["models"][i]["label"]))}</th>' for i in range(len(model_keys)))
            src = (f'<details class="cat-src"><summary>Sources ({len(src_rows)})</summary><div class="cat-src-wrap"><table>'
                   f'<thead><tr><th>Source</th>{head}</tr></thead><tbody>{"".join(src_rows)}</tbody></table></div></details>')
        strip = same_score_strip(data, ck, model_keys)
        cards.append(
            f'<section class="cat-card"><div class="cat-head"><h3>{html.escape(cat["label"])}</h3>'
            f'<span class="cat-n">{html.escape(n_text)}</span></div>'
            f'<p class="cat-blurb">{html.escape(cat.get("blurb") or "")}</p>'
            f'<div class="cat-bars">{"".join(rows)}</div>{strip}{note}{src}</section>')
    return f'<div class="cat-grid">{"".join(cards)}</div>'



def generate_overall_accuracy_svg(data, model_keys, models):
    items = []
    for i, mk in enumerate(model_keys):
        mo = data["model_overall"][mk]
        a, lo, hi = mo["accuracy"] * 100, mo["wilson_lo"] * 100, mo["wilson_hi"] * 100
        items.append({"slot": i, "label": data["models"][i]["label"], "value": a, "lo": lo, "hi": hi,
                      "text": f"{a:.1f}%",
                      "tip": f"{data['models'][i]['label']}: {mo['k']}/{mo['n']} correct ({a:.1f}%, 95% CI {lo:.1f}–{hi:.1f}%)"})
    return hbar_svg(items, vmax=100)


def generate_tokens_per_correct_svg(data, model_keys):
    items = []
    for i, mk in enumerate(model_keys):
        v = data["model_overall"][mk]["tokens_per_correct"]
        if v is not None:
            items.append({"slot": i, "label": data["models"][i]["label"], "value": v, "text": f"{v:,.0f}",
                          "tip": f"{data['models'][i]['label']}: {v:,.0f} output tokens per correct answer"})
    return hbar_svg(items)


def generate_throughput_svg(data, model_keys):
    items, missing = [], []
    for i, mk in enumerate(model_keys):
        v = data["model_overall"][mk]["throughput"]
        if v is None:
            missing.append(data["models"][i]["label"])
        else:
            items.append({"slot": i, "label": data["models"][i]["label"], "value": v, "text": f"{v:.1f}",
                          "tip": f"{data['models'][i]['label']}: {v:.1f} output tokens/sec"})
    note = (f"<p class='muted'>Not measured: {html.escape(', '.join(missing))}.</p>" if missing else "")
    return hbar_svg(items) + note


# ---------------- blind probe (question hidden) ----------------
def blind_summary(rows: List[Dict]) -> List[Dict]:
    """Per (model, source) over the rows marked blind: n scored items, k right, chance = mean of 1/n_choices, a Wilson 95%
    interval, and above_chance = the interval's low end clears chance (the options alone then give the answer away).
    Errored items (correct None) are left out, as in every other score."""
    groups: Dict[Tuple[str, str], List[Dict]] = {}
    for r in rows:
        if r.get("blind") and r.get("correct") is not None:
            groups.setdefault((r["model"], r["source"]), []).append(r)
    out = []
    for (m, src), rs in groups.items():
        n, k = len(rs), sum(1 for r in rs if r["correct"])
        ch = [1 / r["n_choices"] for r in rs if r.get("n_choices")]
        chance = sum(ch) / len(ch) if ch else None
        lo, hi = wilson(k, n)
        out.append({"model": m, "source": src, "n": n, "k": k, "chance": chance, "wilson_lo": lo, "wilson_hi": hi,
                    "above_chance": chance is not None and lo > chance})
    return out


def items_blind_solved(rows: List[Dict]) -> List[str]:
    """Item keys 'category/source/sample_id' answered correctly blind by every model that ran the item (sorted)."""
    ran: Dict[str, Dict[str, bool]] = {}
    for r in rows:
        if r.get("blind"):
            ran.setdefault(f'{r["category"]}/{r["source"]}/{r["sample_id"]}', {})[r["model"]] = bool(r.get("correct"))
    return sorted(k for k, v in ran.items() if v and all(v.values()))


def generate_blind_section(summary: List[Dict], solved: List[str], labels: Dict[str, str], sources: Dict[str, str]) -> str:
    body = "\n".join(
        f"""<tr><td>{html.escape(labels.get(b['model'], b['model']))}</td><td>{html.escape(sources.get(b['source'], b['source']))}</td>"""
        f"""<td class="tabular-nums">{b['k']}/{b['n']}</td><td class="tabular-nums">{b['k'] / b['n'] * 100:.1f}%</td>"""
        f"""<td class="tabular-nums">{'n/a' if b['chance'] is None else f"{b['chance'] * 100:.1f}%"}</td>"""
        f"""<td class="tabular-nums">{b['wilson_lo'] * 100:.1f}–{b['wilson_hi'] * 100:.1f}%</td>"""
        f"""<td>{'yes' if b['above_chance'] else 'no'}</td></tr>""" for b in summary)
    shown = ", ".join(html.escape(k) for k in solved[:20]) + (f" … and {len(solved) - 20} more" if len(solved) > 20 else "")
    line = (f"<p class='muted'>Items every model got right with the question hidden ({len(solved)}): {shown}.</p>" if solved
            else "<p class='muted'>No item was answered correctly blind by every model.</p>")
    return f"""
<div class="section-title">Blind probe (question hidden)</div>
<p class="muted">The same multiple-choice items with the question replaced by a fixed placeholder; only the options are shown. A source marked yes scores above chance on the options alone, so its scores can be partly shortcut. Not part of any score above.</p>
<table>
    <thead><tr><th>Model</th><th>Source</th><th>Right</th><th>Blind accuracy</th><th>Chance</th><th>95% interval</th><th>Above chance</th></tr></thead>
    <tbody>
{body}
    </tbody>
</table>
{line}
"""


def generate_instrument_section(run_models: List[Dict]) -> str:
    """2.4.0: what produced each model's numbers and whether the scoring instrument checked out (logprob probe,
    GGUF hash, server build, GPUs). Empty for runs before 2.4.0, which recorded none of it."""
    entries = [m for m in run_models if m.get("lp_probe") or m.get("provenance")]
    if not entries:
        return ""
    body = []
    for m in entries:
        lp, pv = m.get("lp_probe") or {}, m.get("provenance") or {}
        if not lp:
            probe = "not run"
        elif lp.get("ok"):
            probe = f"ok: {lp['n']} identical requests agree, confidence spread {lp['conf_spread']:.3f}"
        else:
            probe = "WARNING: " + "; ".join(lp.get("why") or ["failed"])
        srv = pv.get("server") or {}
        build = f"{srv['version']} ({srv['commit']})" if srv.get("commit") else srv.get("error", "-")
        if srv.get("remote"):          # --remote: the build is whatever that server reports in /props
            build = f"remote {srv['remote']}: {(pv.get('props') or {}).get('build_info') or 'build unknown'}"
        gpus = ", ".join(g["name"] for g in pv.get("gpus") or []) or "-"
        sa = m.get("server_args") or []
        if "--device" in sa[:-1]:           # the machine lists every GPU; say which one(s) the model used
            gpus += f" (used: {sa[sa.index('--device') + 1]})"
        sha = (pv.get("gguf_sha256") or "-")[:12] + (" (local copy)" if srv.get("remote") else "")
        body.append(f"""<tr><td>{html.escape(m.get("label", m.get("key", "")))}</td><td>{html.escape(probe)}</td>"""
                    f"""<td><code title="{html.escape(pv.get("gguf_sha256") or "")}">{html.escape(sha)}</code></td>"""
                    f"""<td>{html.escape(build)}</td><td>{html.escape(gpus)}</td></tr>""")
    return f"""
<div class="section-title">Instrument checks</div>
<p class="muted">Before trusting a score, check the instrument. Logprob probe: identical multiple-choice requests sent at
the run's own concurrency at the start of each model; their answers must agree, the answer letter's probability must
not spread by more than 0.02, and every generated token must carry a logprob record (the calibration metric reads
them). GGUF sha256 (first 12 characters; hover for all) and server build say exactly what produced the numbers.</p>
<table>
    <thead><tr><th>Model</th><th>Logprob probe</th><th>GGUF sha256</th><th>llama-server build</th><th>GPUs</th></tr></thead>
    <tbody>
{chr(10).join(body)}
    </tbody>
</table>
"""


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python report.py <run_dir>", file=sys.stderr)
        sys.exit(1)
    run_dir = sys.argv[1]
    path = render(run_dir)
    print(path)
