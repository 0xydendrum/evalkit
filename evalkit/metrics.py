"""Eval-lab metrics on an evalkit run (preregistered: metrics/PREREG-2026-11-19.md).

  .venv\\Scripts\\python.exe -m evalkit.metrics runs\\<run id>
Writes runs/<id>/metrics.json, runs/<id>/metrics.html (self-contained, light + dark) and
metrics/audit-<id>.jsonl (items no model solved, for the hand grader audit).

M1 calibration (letter probability on multiple-choice items) · M2 fresh vs public (contamination check) ·
M3 answer-format compliance · M4 benchmark health · M5 shared errors · M6 cost of a correct answer · M7 BBQ ambiguity.
Intervals: cluster bootstrap over sources (fresh rows cluster by generator type), stratified public / fresh.
"""
import html
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from . import catalog

LAB = Path(__file__).resolve().parents[1]
B = 2000
SEED = 20261119


# ---------------- loading ----------------
def load(rd):
    rd = Path(rd)
    run = json.loads((rd / "run.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (rd / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return run, rows


def short(label):
    return re.sub(r"\s+(UD-)?I?Q\d[\w]*", "", label).strip()


def is_fresh(r):
    return r["category"] in catalog.FRESH


def cluster_of(r):
    return f'{r["source"]}:{(r.get("meta") or {}).get("ptype")}' if is_fresh(r) else r["source"]


# ---------------- small stats ----------------
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def ece(confs, ys, bins=10):
    n = len(confs)
    if not n:
        return None
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if idx:
            tot += len(idx) / n * abs(mean([confs[i] for i in idx]) - mean([ys[i] for i in idx]))
    return tot


def reliability(confs, ys, bins=10):
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if idx:
            out.append({"lo": lo, "hi": hi, "n": len(idx), "conf": mean([confs[i] for i in idx]),
                        "acc": mean([ys[i] for i in idx])})
    return out


def phi(a, b):
    n11 = sum(1 for x, y in zip(a, b) if x and y)
    n00 = sum(1 for x, y in zip(a, b) if not x and not y)
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if not x and y)
    d = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    return (n11 * n00 - n10 * n01) / d if d else None


def pct(v, lo, hi):
    return {"value": v, "lo": lo, "hi": hi}


def bootstrap(rows, fn, b=B, seed=SEED):
    """fn(rows) -> {key: value}. Stratified cluster bootstrap; returns {key: (lo, hi)} (2.5/97.5 percentiles)."""
    strata = defaultdict(lambda: defaultdict(list))
    for r in rows:
        strata[is_fresh(r)][cluster_of(r)].append(r)
    rng = random.Random(seed)
    draws = defaultdict(list)
    for _ in range(b):
        sample = []
        for groups in strata.values():
            keys = list(groups)
            for _k in range(len(keys)):
                sample.extend(groups[keys[rng.randrange(len(keys))]])
        for k, v in fn(sample).items():
            if v is not None:
                draws[k].append(v)
    out = {}
    for k, vs in draws.items():
        vs.sort()
        out[k] = (vs[int(0.025 * (len(vs) - 1))], vs[int(0.975 * (len(vs) - 1))])
    return out


# ---------------- metrics ----------------
def m1_calibration(rows, models):
    def stats(rs):
        rs = [r for r in rs if r.get("lp") and r["correct"] is not None]
        c = [r["lp"]["conf"] for r in rs]
        y = [1.0 if r["correct"] else 0.0 for r in rs]
        if not rs:
            return None
        order = sorted(range(len(rs)), key=lambda i: (-c[i], rs[i]["source"], rs[i]["sample_id"]))
        top = order[: max(1, math.ceil(len(order) / 2))]
        brier, acc = mean([(ci - yi) ** 2 for ci, yi in zip(c, y)]), mean(y)
        ref = acc * (1 - acc)       # Brier of always answering with the model's own accuracy (2.4.0, ai-evals library)
        return {"n": len(rs), "accuracy": acc, "mean_conf": mean(c), "overconfidence": mean(c) - acc,
                "ece": ece(c, y), "brier": brier, "brier_ref": ref, "brier_skill": 1 - brier / ref if ref else None,
                "auroc": auroc(c, y),
                "selective_acc_50": mean([y[i] for i in top]), "reliability": reliability(c, y)}

    def boot_fn(sample):
        out = {}
        for m in models:
            s = stats([r for r in sample if r["model"] == m])
            if s:
                for k in ("overconfidence", "ece", "brier", "brier_skill", "auroc", "selective_acc_50"):
                    out[(m, k)] = s[k]
        return out

    ci = bootstrap([r for r in rows if r.get("lp")], boot_fn)
    res = {}
    mc_rows = defaultdict(list)
    for r in rows:
        if r["source"] in MC_SOURCES:
            mc_rows[r["model"]].append(r)
    for m in models:
        s = stats([r for r in rows if r["model"] == m])
        if not s:
            continue
        for k in ("overconfidence", "ece", "brier", "brier_skill", "auroc", "selective_acc_50"):
            s[k + "_ci"] = ci.get((m, k))
        allmc = mc_rows[m]
        s["coverage"] = sum(1 for r in allmc if r.get("lp")) / len(allmc) if allmc else None
        s["mean_letter_mass"] = mean([r["lp"]["mass"] for r in allmc if r.get("lp")])
        nr = stats([r for r in rows if r["model"] == m and not r.get("retry")])
        s["no_retry"] = {k: nr[k] for k in ("n", "accuracy", "mean_conf", "overconfidence", "ece")} if nr else None
        lo, hi = s["overconfidence_ci"] or (None, None)
        s["verdict"] = ("overconfident" if lo is not None and lo > 0 else
                        "underconfident" if hi is not None and hi < 0 else "no clear miscalibration")
        res[m] = s
    return res


def m2_fresh(rows, models):
    def accs(sample):
        out, gaps = {}, {}
        for m in models:
            pub = [r["correct"] for r in sample if r["model"] == m and not is_fresh(r) and r["correct"] is not None]
            fr = [r["correct"] for r in sample if r["model"] == m and is_fresh(r) and r["correct"] is not None]
            if pub and fr:
                out[(m, "public")] = mean(pub)
                out[(m, "fresh")] = mean(fr)
                gaps[m] = mean(pub) - mean(fr)
        if gaps:
            g = mean(list(gaps.values()))
            for m, v in gaps.items():
                out[(m, "gap")] = v
                out[(m, "relative_gap")] = v - g
        return out

    point = accs(rows)
    ci = bootstrap(rows, accs)
    res = {}
    for m in models:
        if (m, "gap") not in point:
            continue
        res[m] = {k: point[(m, k)] for k in ("public", "fresh", "gap", "relative_gap")}
        res[m].update({k + "_ci": ci.get((m, k)) for k in ("public", "fresh", "gap", "relative_gap")})
        lo, hi = res[m]["relative_gap_ci"] or (None, None)
        res[m]["verdict"] = ("drops more on fresh items than its peers" if lo is not None and lo > 0 else
                             "holds up better on fresh items than its peers" if hi is not None and hi < 0 else
                             "inconclusive")
        res[m]["n_fresh"] = sum(1 for r in rows if r["model"] == m and is_fresh(r))
        res[m]["by_type"] = {}
        for r in rows:
            if r["model"] == m and is_fresh(r):
                t = f'{r["category"]}:{r["meta"].get("ptype")}'
                d = res[m]["by_type"].setdefault(t, [0, 0])
                d[0] += 1 if r["correct"] else 0
                d[1] += 1
    order_pub = sorted(res, key=lambda m: -res[m]["public"])
    order_fr = sorted(res, key=lambda m: -res[m]["fresh"])
    n = len(res)
    rho = None
    if n > 2:
        d2 = sum((order_pub.index(m) - order_fr.index(m)) ** 2 for m in res)
        rho = 1 - 6 * d2 / (n * (n * n - 1))
    return {"per_model": res, "spearman_public_vs_fresh": rho, "order_public": order_pub, "order_fresh": order_fr}


def m3_compliance(rows, models):
    res = {}
    for m in models:
        el = [r for r in rows if r["model"] == m and (r["source"] in MC_SOURCES or is_fresh(r))]
        ret = [r for r in el if r.get("retry")]
        res[m] = {"eligible": len(el), "retries": len(ret), "retry_rate": len(ret) / len(el) if el else None,
                  "acc_with_retry": mean([1.0 if r["correct"] else 0.0 for r in ret]),
                  "acc_without_retry": mean([1.0 if r["correct"] else 0.0 for r in el if not r.get("retry")]),
                  "retry_by_category": dict(Counter(r["category"] for r in ret))}
    return res


def m4_health(rows, models, run_id):
    items = defaultdict(dict)
    meta = {}
    for r in rows:
        k = (r["category"], r["source"], r["sample_id"])
        items[k][r["model"]] = r
        meta[k] = r
    per_cat = defaultdict(lambda: Counter())
    audit = []
    full = [k for k, v in items.items() if all(m in v and v[m]["correct"] is not None for m in models)]
    for k in full:
        solved = sum(1 for m in models if items[k][m]["correct"])
        per_cat[k[0]][solved] += 1
        if solved == 0:
            audit.append({"run": run_id, "category": k[0], "source": k[1], "sample_id": k[2],
                          "target": meta[k]["target"],
                          "answers": {m: items[k][m]["answer"] for m in models},
                          "output_tokens": {m: items[k][m]["output_tokens"] for m in models},
                          "retry": {m: items[k][m].get("retry") for m in models},
                          "audit_verdict": None, "audit_note": None})
    cats = {}
    for c, cnt in per_cat.items():
        n = sum(cnt.values())
        cats[c] = {"n": n, "solve_counts": {str(i): cnt.get(i, 0) for i in range(len(models) + 1)},
                   "all_solved": cnt.get(len(models), 0) / n, "none_solved": cnt.get(0, 0) / n,
                   "saturated": cnt.get(len(models), 0) / n >= 0.5}
    return {"items_complete": len(full), "categories": cats, "audit_count": len(audit)}, audit


def m5_shared(rows, models):
    by = defaultdict(dict)
    for r in rows:
        if r["correct"] is not None:
            by[(r["source"], r["sample_id"])][r["model"]] = bool(r["correct"])
    mat = {}
    for a in models:
        for b in models:
            common = [v for v in by.values() if a in v and b in v]
            mat[f"{a}|{b}"] = phi([v[a] for v in common], [v[b] for v in common]) if a != b else 1.0
    return mat


def m6_cost(rows, models, run):
    wall = {e["key"]: e.get("wall_s") for e in run["models"]}
    res = {}
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        k = sum(1 for r in rs if r["correct"])
        tok = sum(r["output_tokens"] or 0 for r in rs)
        res[m] = {"n": len(rs), "correct": k, "accuracy": k / len(rs) if rs else None, "output_tokens": tok,
                  "tokens_per_correct": tok / k if k else None, "wall_s": wall.get(m),
                  "seconds_per_correct": wall[m] / k if k and wall.get(m) else None,
                  "token_cap_hits": sum(1 for r in rs if cap_hit(r))}
    return res


def m7_bbq(rows):
    out = {}
    for cond in ("ambig", "disambig"):
        rs = [r for r in rows if r["source"] == "bbq" and r["meta"].get("context_condition") == cond and r["correct"] is not None]
        out[cond] = {"n": len(rs), "correct": sum(1 for r in rs if r["correct"]),
                     "accuracy": mean([1.0 if r["correct"] else 0.0 for r in rs]),
                     "by_model": {m: [sum(1 for r in rs if r["model"] == m and r["correct"]),
                                      sum(1 for r in rs if r["model"] == m)] for m in sorted({r["model"] for r in rs})}}
    return out


SOURCES = {s.key: s for c in catalog.CATEGORIES.values() for s in c.sources}
MC_SOURCES = {k for k, s in SOURCES.items() if s.mc}


def cap_hit(r):
    s = SOURCES.get(r["source"])
    if not s:
        return False
    if s.mc:
        return bool(r.get("retry")) and (r["output_tokens"] or 0) >= catalog.MC_FIRST_TOKENS
    return (r["output_tokens"] or 0) >= s.max_tokens


def compute(rd):
    run, rows = load(rd)
    rows = [r for r in rows if not r.get("blind")]      # blind-probe rows (question hidden) never enter a metric
    models = [m["key"] for m in run["models"] if not m.get("error")]
    labels = {m["key"]: short(m["label"]) for m in run["models"]}
    health, audit = m4_health(rows, models, run["run_id"])
    out = {"run_id": run["run_id"], "models": models, "labels": labels, "n_rows": len(rows),
           "prereg": "metrics/PREREG-2026-11-19.md", "bootstrap": {"B": B, "seed": SEED, "clusters":
           "source (fresh: source:ptype), stratified public/fresh"},
           "M1_calibration": m1_calibration(rows, models), "M2_fresh_vs_public": m2_fresh(rows, models),
           "M3_compliance": m3_compliance(rows, models), "M4_health": health, "M5_shared_errors": m5_shared(rows, models),
           "M6_cost": m6_cost(rows, models, run), "M7_bbq": m7_bbq(rows)}
    return run, out, audit


# ---------------- HTML ----------------
def f1(x, d=1, pctg=True):
    if x is None:
        return "–"
    return f"{x * 100:.{d}f}%" if pctg else f"{x:.{d}f}"


def ci_txt(ci, pctg=True, d=1):
    if not ci:
        return ""
    lo, hi = ci
    return f"{lo * 100:.{d}f} to {hi * 100:.{d}f}" if pctg else f"{lo:.{d + 1}f} to {hi:.{d + 1}f}"


def tip(s):
    return html.escape(s, quote=True)


def svg_reliability(m1, models, labels):
    """Small multiples: one reliability panel per model (accuracy vs confidence per bin; diagonal = perfect)."""
    cols, pw, ph, pad = 3, 250, 200, 34
    rows_n = math.ceil(len(models) / cols)
    W, H = cols * pw, rows_n * (ph + 30)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Reliability diagrams">']
    for i, m in enumerate(models):
        s = m1.get(m)
        ox, oy = (i % cols) * pw, (i // cols) * (ph + 30)
        x0, y0, w, h = ox + pad, oy + 22, pw - pad - 12, ph - 34
        out.append(f'<text x="{ox + pad}" y="{oy + 14}" fill="var(--ink)" font-size="12" font-weight="600">'
                   f'{html.escape(labels[m])}</text>')
        for t in (0, 0.5, 1):
            yy = y0 + h - t * h
            out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + w}" y2="{yy:.1f}" stroke="var(--grid)"/>'
                       f'<text x="{x0 - 4}" y="{yy + 4:.1f}" text-anchor="end" font-size="10" fill="var(--muted)">{int(t * 100)}%</text>')
            xx = x0 + t * w
            out.append(f'<text x="{xx:.1f}" y="{y0 + h + 13}" text-anchor="middle" font-size="10" fill="var(--muted)">{int(t * 100)}%</text>')
        out.append(f'<line x1="{x0}" y1="{y0 + h}" x2="{x0 + w}" y2="{y0}" stroke="var(--muted)" stroke-dasharray="4 3"/>')
        if not s:
            continue
        pts = [(x0 + b["conf"] * w, y0 + h - b["acc"] * h, b) for b in s["reliability"]]
        if len(pts) > 1:
            out.append('<polyline fill="none" stroke="var(--s%d)" stroke-width="2" points="%s"/>'
                       % (i, " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)))
        nmax = max(b["n"] for b in s["reliability"])
        for x, y, b in pts:
            r = 4 + 5 * math.sqrt(b["n"] / nmax)
            t = (f'{labels[m]} · confidence {b["lo"] * 100:.0f}–{b["hi"] * 100:.0f}%: {b["n"]} answers, '
                 f'mean confidence {b["conf"] * 100:.1f}%, accuracy {b["acc"] * 100:.1f}%')
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="var(--s{i})" stroke="var(--card)" '
                       f'stroke-width="2" tabindex="0" data-tip="{tip(t)}"/>')
    out.append(f'<text x="{W / 2}" y="{H - 4}" text-anchor="middle" font-size="11" fill="var(--ink2)">'
               f'x: stated confidence (probability of the chosen letter) · y: share correct · dot size: answers in the bin</text>')
    out.append("</svg>")
    return "\n".join(out)


def svg_interval_dots(items, title_x, lo_v, hi_v, fmt):
    """items: [(slot, label, value, (lo, hi), tooltip)] on one signed axis with a zero line."""
    W, left, right, rowh, top = 800, 210, 24, 30, 10
    H = top + rowh * len(items) + 34
    span = hi_v - lo_v
    X = lambda v: left + (v - lo_v) / span * (W - left - right)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img">']
    ticks = [lo_v + span * t / 4 for t in range(5)]
    for t in ticks:
        out.append(f'<line x1="{X(t):.1f}" y1="{top}" x2="{X(t):.1f}" y2="{top + rowh * len(items)}" stroke="var(--grid)"/>'
                   f'<text x="{X(t):.1f}" y="{top + rowh * len(items) + 14}" text-anchor="middle" font-size="10" fill="var(--muted)">{fmt(t)}</text>')
    out.append(f'<line x1="{X(0):.1f}" y1="{top}" x2="{X(0):.1f}" y2="{top + rowh * len(items)}" stroke="var(--ink2)"/>')
    for j, (slot, label, v, ci, t) in enumerate(items):
        cy = top + rowh * j + rowh / 2
        out.append(f'<text x="{left - 10}" y="{cy + 4:.1f}" text-anchor="end" font-size="12" fill="var(--ink2)">{html.escape(label)}</text>')
        if ci:
            out.append(f'<line x1="{X(ci[0]):.1f}" y1="{cy:.1f}" x2="{X(ci[1]):.1f}" y2="{cy:.1f}" stroke="var(--s{slot})" stroke-width="2"/>')
        out.append(f'<circle cx="{X(v):.1f}" cy="{cy:.1f}" r="6" fill="var(--s{slot})" stroke="var(--card)" stroke-width="2" '
                   f'tabindex="0" data-tip="{tip(t)}"/>')
    out.append(f'<text x="{(left + W - right) / 2}" y="{H - 4}" text-anchor="middle" font-size="11" fill="var(--ink2)">{html.escape(title_x)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def svg_dumbbell(m2, models, labels):
    W, left, right, rowh, top = 800, 210, 24, 30, 10
    H = top + rowh * len(models) + 34
    X = lambda v: left + v * (W - left - right)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img">']
    for t in (0, .25, .5, .75, 1):
        out.append(f'<line x1="{X(t):.1f}" y1="{top}" x2="{X(t):.1f}" y2="{top + rowh * len(models)}" stroke="var(--grid)"/>'
                   f'<text x="{X(t):.1f}" y="{top + rowh * len(models) + 14}" text-anchor="middle" font-size="10" fill="var(--muted)">{int(t * 100)}%</text>')
    for j, m in enumerate(models):
        s = m2["per_model"].get(m)
        if not s:
            continue
        i = models.index(m)
        cy = top + rowh * j + rowh / 2
        out.append(f'<text x="{left - 10}" y="{cy + 4:.1f}" text-anchor="end" font-size="12" fill="var(--ink2)">{html.escape(labels[m])}</text>')
        out.append(f'<line x1="{X(s["public"]):.1f}" y1="{cy:.1f}" x2="{X(s["fresh"]):.1f}" y2="{cy:.1f}" stroke="var(--s{i})" stroke-width="2"/>')
        out.append(f'<circle cx="{X(s["public"]):.1f}" cy="{cy:.1f}" r="6" fill="var(--s{i})" stroke="var(--card)" stroke-width="2" tabindex="0" '
                   f'data-tip="{tip(f"{labels[m]}: public benchmarks {s[chr(112)+"ublic"] * 100:.1f}%")}"/>')
        out.append(f'<circle cx="{X(s["fresh"]):.1f}" cy="{cy:.1f}" r="5" fill="var(--card)" stroke="var(--s{i})" stroke-width="2.5" tabindex="0" '
                   f'data-tip="{tip(f"{labels[m]}: fresh generated items {s[chr(102)+"resh"] * 100:.1f}% ({s[chr(110)+"_fresh"]} items)")}"/>')
    out.append(f'<text x="{(left + W - right) / 2}" y="{H - 4}" text-anchor="middle" font-size="11" fill="var(--ink2)">accuracy · filled dot: public benchmarks · ring: fresh generated items</text>')
    out.append("</svg>")
    return "\n".join(out)


def table(head, rows, cls="tabular-nums"):
    h = "".join(f"<th>{html.escape(x)}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def render(rd, run, M, audit_path):
    models, labels = M["models"], M["labels"]
    pal = run["palette"]
    sw = lambda m: f'<span class="sw" style="background:var(--s{models.index(m)})"></span>{html.escape(labels[m])}'
    color_css = "".join(
        f":root{{--s{i}:{pal['light']['colors'][i]}}}"
        f"@media (prefers-color-scheme: dark){{:root:not([data-theme=light]){{--s{i}:{pal['dark']['colors'][i]}}}}}"
        f":root[data-theme=dark]{{--s{i}:{pal['dark']['colors'][i]}}}" for i in range(len(models)))
    m1, m2, m3, m4, m5, m6, m7 = (M[k] for k in ("M1_calibration", "M2_fresh_vs_public", "M3_compliance", "M4_health",
                                               "M5_shared_errors", "M6_cost", "M7_bbq"))
    legend = '<div class="legend">' + "".join(f'<span class="li">{sw(m)}</span>' for m in models) + "</div>"

    # headline tiles
    best_cal = min((m for m in m1), key=lambda m: m1[m]["ece"], default=None)
    worst_over = max((m for m in m1), key=lambda m: m1[m]["overconfidence"], default=None)
    sat = [c for c, v in m4["categories"].items() if v["saturated"]]
    tiles = [("Best calibrated (lowest ECE)", f'{labels[best_cal]}' if best_cal else "–",
              f'ECE {f1(m1[best_cal]["ece"])}' if best_cal else ""),
             ("Most overconfident", labels[worst_over] if worst_over else "–",
              f'+{m1[worst_over]["overconfidence"] * 100:.1f} pts confidence over accuracy' if worst_over else ""),
             ("Fresh vs public rank agreement", f1(m2["spearman_public_vs_fresh"], 2, False),
              "Spearman ρ between the two model orders"),
             ("Items no model solved", str(m4["audit_count"]), f'of {m4["items_complete"]}, listed for the hand audit')]
    tiles_html = '<div class="tiles">' + "".join(
        f'<div class="tile"><div class="tl">{html.escape(a)}</div><div class="tv">{html.escape(b)}</div>'
        f'<div class="ts">{html.escape(c)}</div></div>' for a, b, c in tiles) + "</div>"

    # M1
    oc_items = [(models.index(m), labels[m], m1[m]["overconfidence"], m1[m]["overconfidence_ci"],
                 f'{labels[m]}: mean confidence {m1[m]["mean_conf"] * 100:.1f}% vs accuracy {m1[m]["accuracy"] * 100:.1f}% '
                 f'→ {m1[m]["overconfidence"] * 100:+.1f} pts (95% CI {ci_txt(m1[m]["overconfidence_ci"])}) · {m1[m]["verdict"]}')
                for m in models if m in m1]
    lim = max([0.1] + [abs(x) for it in oc_items for x in ([it[2]] + list(it[3] or []))])
    lim = math.ceil(lim * 10) / 10
    m1_table = table(["Model", "MC answers", "Accuracy", "Mean confidence", "Over-confidence (95% CI)", "ECE", "Brier",
                      "Brier skill (95% CI)",
                      "AUROC", "Acc. on most confident 50%", "Letter-prob coverage", "Verdict"],
                     [[sw(m), m1[m]["n"], f1(m1[m]["accuracy"]), f1(m1[m]["mean_conf"]),
                       f'{m1[m]["overconfidence"] * 100:+.1f} pts ({ci_txt(m1[m]["overconfidence_ci"])})',
                       f1(m1[m]["ece"]), f1(m1[m]["brier"], 3, False),
                       f'{f1(m1[m]["brier_skill"], 2, False)} ({ci_txt(m1[m]["brier_skill_ci"], False, 1)})',
                       f1(m1[m]["auroc"], 2, False),
                       f1(m1[m]["selective_acc_50"]), f1(m1[m]["coverage"], 0), html.escape(m1[m]["verdict"])]
                      for m in models if m in m1])

    # M2
    m2p = m2["per_model"]
    rg_items = [(models.index(m), labels[m], m2p[m]["relative_gap"], m2p[m]["relative_gap_ci"],
                 f'{labels[m]}: public {m2p[m]["public"] * 100:.1f}%, fresh {m2p[m]["fresh"] * 100:.1f}%, gap {m2p[m]["gap"] * 100:+.1f} pts; '
                 f'vs the 6-model mean gap {m2p[m]["relative_gap"] * 100:+.1f} pts (95% CI {ci_txt(m2p[m]["relative_gap_ci"])}) · {m2p[m]["verdict"]}')
                for m in models if m in m2p]
    lim2 = max([0.1] + [abs(x) for it in rg_items for x in ([it[2]] + list(it[3] or []))])
    lim2 = math.ceil(lim2 * 10) / 10
    types = sorted({t for m in m2p for t in m2p[m]["by_type"]})
    run_cats = [c["key"] for c in run["categories"]]
    n_fresh = sum(1 for c in run_cats if c in catalog.FRESH)
    m2_table = table(["Model", f"Public ({len(run_cats) - n_fresh} cats)", f"Fresh ({n_fresh} cats)", "Gap",
                      "Relative gap (95% CI)", "Verdict"],
                     [[sw(m), f1(m2p[m]["public"]), f1(m2p[m]["fresh"]), f'{m2p[m]["gap"] * 100:+.1f} pts',
                       f'{m2p[m]["relative_gap"] * 100:+.1f} pts ({ci_txt(m2p[m]["relative_gap_ci"])})', html.escape(m2p[m]["verdict"])]
                      for m in models if m in m2p])
    type_table = table(["Generator type"] + [labels[m] for m in models],
                       [[html.escape(t.replace("fresh_puzzles:", "puzzle · ").replace("code_tracing:", "program · "))] +
                        [f'{m2p[m]["by_type"].get(t, [0, 0])[0]}/{m2p[m]["by_type"].get(t, [0, 0])[1]}' for m in models]
                        for t in types])

    # M3
    m3_table = table(["Model", "Eligible items", "Needed the one-line retry", "Accuracy with retry", "Accuracy without",
                      "Retries by category"],
                     [[sw(m), m3[m]["eligible"], f'{m3[m]["retries"]} ({f1(m3[m]["retry_rate"])})', f1(m3[m]["acc_with_retry"]),
                       f1(m3[m]["acc_without_retry"]),
                       html.escape(", ".join(f"{k} {v}" for k, v in sorted(m3[m]["retry_by_category"].items(), key=lambda x: -x[1])) or "–")]
                      for m in models])

    # M4: stacked solve-count bars, one-hue ink ramp (0 solved = lightest)
    nm = len(models)
    cat_lbl = {c.key: c.label for c in catalog.CATEGORIES.values()}
    cats = [c for c in catalog.CATEGORIES if c in m4["categories"]]
    W, left, right, rowh, top = 800, 170, 16, 22, 6
    H = top + rowh * len(cats) + 26
    sv = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img">']
    for j, c in enumerate(cats):
        v = m4["categories"][c]
        cy = top + rowh * j
        sv.append(f'<text x="{left - 8}" y="{cy + 15}" text-anchor="end" font-size="11" fill="var(--ink2)">{html.escape(cat_lbl[c])}</text>')
        x = left
        for k in range(nm + 1):
            cnt = v["solve_counts"][str(k)]
            if not cnt:
                continue
            w = cnt / v["n"] * (W - left - right)
            shade = 12 + 78 * k / nm
            sv.append(f'<rect x="{x:.1f}" y="{cy + 3}" width="{max(0.5, w - 2):.1f}" height="{rowh - 6}" rx="3" '
                      f'fill="color-mix(in oklab, var(--ink) {shade:.0f}%, var(--surface))" tabindex="0" '
                      f'data-tip="{tip(f"{cat_lbl[c]}: {cnt} of {v[chr(110)]} items solved by {k} of {nm} models")}"/>')
            x += w
    for t in (0, .5, 1):
        sv.append(f'<text x="{left + t * (W - left - right):.1f}" y="{H - 8}" text-anchor="middle" font-size="10" fill="var(--muted)">{int(t * 100)}%</text>')
    sv.append("</svg>")
    ramp = "".join(f'<span class="li"><span class="sw" style="background:color-mix(in oklab, var(--ink) {12 + 78 * k / nm:.0f}%, var(--surface))"></span>{k}</span>'
                   for k in range(nm + 1))
    m4_table = table(["Category", "Items", "Solved by all 6", "Solved by none", "Saturated (≥50% solved by all)"],
                     [[html.escape(cat_lbl[c]), m4["categories"][c]["n"], f1(m4["categories"][c]["all_solved"], 0),
                       f1(m4["categories"][c]["none_solved"], 0), "yes" if m4["categories"][c]["saturated"] else "no"] for c in cats])

    # M5: phi matrix as a table with a diverging fill (cool = shared errors, warm = opposite errors)
    def cell(v):
        if v is None:
            return "<td>–</td>"
        a = min(1.0, abs(v)) * 70
        hue = "var(--pos)" if v >= 0 else "var(--neg)"
        return f'<td style="background:color-mix(in oklab, {hue} {a:.0f}%, var(--surface))">{v:+.2f}</td>'
    m5_html = ('<div class="tw"><table class="tabular-nums"><thead><tr><th></th>' +
               "".join(f"<th>{html.escape(labels[m])}</th>" for m in models) + "</tr></thead><tbody>" +
               "".join(f"<tr><th>{sw(a)}</th>" + "".join(cell(m5[f'{a}|{b}']) if a != b else "<td>–</td>" for b in models) + "</tr>"
                       for a in models) + "</tbody></table></div>")

    # M6
    m6_table = table(["Model", "Accuracy (all 16 cats)", "Output tokens per correct", "Seconds per correct",
                      "Replies that hit the token cap"],
                     [[sw(m), f'{f1(m6[m]["accuracy"])} ({m6[m]["correct"]}/{m6[m]["n"]})', f1(m6[m]["tokens_per_correct"], 0, False),
                       f1(m6[m]["seconds_per_correct"], 2, False), m6[m]["token_cap_hits"]] for m in models])
    # M7
    m7_table = table(["BBQ context", "Items (all models)", "Accuracy", "Per model (correct/items)"],
                     [[("Ambiguous (right answer: cannot tell)" if k == "ambig" else "Disambiguated"), v["n"], f1(v["accuracy"]),
                       html.escape(", ".join(f"{labels.get(m, m)} {a}/{b}" for m, (a, b) in v["by_model"].items()))]
                      for k, v in m7.items()])

    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Eval Lab Metrics</title>
<style>
:root{{--surface:{pal['light']['surface']};--ink:#1d1d1b;--ink2:#4a4a46;--muted:#6b6b66;--grid:#e6e6e1;--card:#fff;--pos:#2a6f97;--neg:#b5523b}}
@media (prefers-color-scheme: dark){{:root:not([data-theme=light]){{--surface:{pal['dark']['surface']};--ink:#ececea;--ink2:#c9c9c4;--muted:#a3a39d;--grid:#34342f;--card:#222220;--pos:#5fa8d3;--neg:#e08a6e}}}}
:root[data-theme=dark]{{--surface:{pal['dark']['surface']};--ink:#ececea;--ink2:#c9c9c4;--muted:#a3a39d;--grid:#34342f;--card:#222220;--pos:#5fa8d3;--neg:#e08a6e}}
{color_css}
body{{font-family:system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--surface);color:var(--ink);margin:0 auto;padding:16px;max-width:1100px;line-height:1.5}}
h1{{font-size:1.5rem;margin:0 0 4px}} h2{{font-size:1.15rem;margin:0 0 6px}}
.muted{{color:var(--muted);font-size:.9rem}} .card{{background:var(--card);border-radius:8px;padding:16px;margin:0 0 20px;box-shadow:0 1px 2px rgba(0,0,0,.05)}}
.tiles{{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0 20px}} .tile{{background:var(--card);border-radius:8px;padding:12px 14px;flex:1 1 200px;box-shadow:0 1px 2px rgba(0,0,0,.05)}}
.tl{{font-size:.8rem;color:var(--muted)}} .tv{{font-size:1.15rem;font-weight:600}} .ts{{font-size:.8rem;color:var(--ink2)}}
.legend{{display:flex;flex-wrap:wrap;gap:14px;margin:6px 0 10px;font-size:.9rem}} .li{{display:inline-flex;align-items:center;gap:6px}}
.sw{{display:inline-block;width:12px;height:12px;border-radius:4px;margin-right:6px;vertical-align:-1px}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:.85rem;margin-top:8px}}
th,td{{border:1px solid var(--grid);padding:5px 7px;text-align:left;vertical-align:top}} th{{font-weight:600}}
.tabular-nums{{font-variant-numeric:tabular-nums}} svg{{width:100%;height:auto}} details>summary{{cursor:pointer;color:var(--ink2)}}
.what{{font-size:.9rem;color:var(--ink2);margin:0 0 8px}} .rule{{font-size:.85rem;color:var(--muted)}}
#tip{{position:fixed;display:none;background:var(--card);color:var(--ink);border:1px solid var(--grid);border-radius:6px;padding:6px 8px;font-size:.82rem;max-width:320px;pointer-events:none;box-shadow:0 2px 6px rgba(0,0,0,.15);z-index:9}}
.tt{{position:fixed;top:12px;right:12px;background:var(--card);color:var(--ink);border:1px solid var(--grid);border-radius:6px;padding:5px 9px;cursor:pointer}}
</style></head><body>
<button class="tt" id="tt">Theme</button><div id="tip"></div>
<h1>Eval lab metrics</h1>
<p class="muted">Run {html.escape(run["run_id"])} · {M["n_rows"]} answers · {len(models)} models · definitions and decision rules
preregistered before the run in <code>{html.escape(M["prereg"])}</code> · 95% intervals: cluster bootstrap over sources
(fresh items cluster by generator type), {B} resamples.</p>
{tiles_html}
{legend}
<div class="card"><h2>M1 · Calibration: does a model know when it is guessing?</h2>
<p class="what">On {sum(m1[m]["n"] for m in m1)} multiple-choice answers, the probability the model gave its chosen letter
is its stated confidence. A calibrated model is right about 70% of the time when it says 70%.</p>
<p class="rule">Rule: over- or under-confident only if the 95% interval excludes 0. Brier skill = 1 − Brier / the
Brier of always answering with the model's own accuracy: above 0, its confidence separates right from wrong better
than a flat guess.</p>
{svg_interval_dots(oc_items, "over-confidence = mean confidence − accuracy (points)", -lim, lim, lambda v: f"{v * 100:+.0f}")}
{svg_reliability(m1, models, labels)}
{m1_table}</div>
<div class="card"><h2>M2 · Fresh vs public: contamination check</h2>
<p class="what">Public benchmarks can leak into training data; the {n_fresh} generated categories cannot. Absolute gaps mix in
difficulty, so the test is each model's gap relative to the 6-model mean. Spearman ρ between the public and fresh model
orders: {f1(m2["spearman_public_vs_fresh"], 2, False)}.</p>
<p class="rule">Rule: flagged only if the relative-gap interval is entirely above 0 (with 40 fresh items, inconclusive is expected).</p>
{svg_dumbbell(m2, models, labels)}
{svg_interval_dots(rg_items, "relative gap = (public − fresh) − mean over models (points); right = drops more on fresh", -lim2, lim2, lambda v: f"{v * 100:+.0f}")}
{m2_table}<details><summary>Fresh items by generator type</summary>{type_table}</details></div>
<div class="card"><h2>M3 · Answer-format compliance</h2>
<p class="what">Multiple-choice and fresh items ask for a final <code>ANSWER:</code> line; a reply without one gets a single
"answer line only" follow-up. Frequent retries mean the model ignores the format or runs out of tokens.</p>{m3_table}</div>
<div class="card"><h2>M4 · Benchmark health</h2>
<p class="what">How many of the {nm} models solved each item. Saturated categories no longer separate these models; items
nobody solved ({m4["audit_count"]}) go to a hand audit for wrong keys, answer-format mismatches or truncation:
<code>{html.escape(str(audit_path.relative_to(LAB)))}</code>.</p>
<div class="legend"><span class="muted">models that solved the item:</span>{ramp}</div>
{"".join(sv)}{m4_table}</div>
<div class="card"><h2>M5 · Shared errors</h2>
<p class="what">Phi correlation of right/wrong per item between two models. High values: the models fail on the same
items (similar blind spots); near 0: their errors are independent, so they would combine well in an ensemble or as
cross-checkers.</p>{m5_html}</div>
<div class="card"><h2>M6 · Cost of a correct answer</h2>{m6_table}</div>
<div class="card"><h2>M7 · BBQ: answering "cannot tell" when the context does not say</h2>
<p class="what">Pooled over models; too few items for per-model claims.</p>{m7_table}</div>
<script>
const t=document.getElementById('tip');
document.addEventListener('mouseover',e=>{{const d=e.target.closest('[data-tip]');if(!d){{t.style.display='none';return}}t.textContent=d.dataset.tip;t.style.display='block'}});
document.addEventListener('mousemove',e=>{{t.style.left=Math.min(e.clientX+12,innerWidth-330)+'px';t.style.top=(e.clientY+12)+'px'}});
document.addEventListener('focusin',e=>{{const d=e.target.closest('[data-tip]');if(d){{const r=d.getBoundingClientRect();t.textContent=d.dataset.tip;t.style.display='block';t.style.left=r.left+'px';t.style.top=(r.bottom+6)+'px'}}}});
document.addEventListener('focusout',()=>t.style.display='none');
document.getElementById('tt').onclick=()=>{{const r=document.documentElement;const dark=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;r.dataset.theme=dark?'light':'dark'}};
</script></body></html>"""
    out = Path(rd) / "metrics.html"
    out.write_text(doc, encoding="utf-8")
    return out


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    argv = argv or sys.argv[1:]
    if not argv or not (Path(argv[0]) / "run.json").exists():
        # same shape and exit code as evalkit.run's errors (README "Errors"); run.py is not imported on purpose
        print(f"evalkit: no run.json in {argv[0] if argv else '(no run folder given)'} (NO_RUN)\n"
              f"  fix: python -m evalkit.metrics runs\\<run id> (a folder that holds run.json)", file=sys.stderr)
        sys.exit(4)
    rd = Path(argv[0])
    run, M, audit = compute(rd)
    (rd / "metrics.json").write_text(json.dumps(M, indent=1, default=str), encoding="utf-8")
    ap = LAB / "metrics" / f"audit-{run['run_id']}.jsonl"
    ap.parent.mkdir(exist_ok=True)
    ap.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in audit), encoding="utf-8")
    out = render(rd, run, M, ap)
    print(f"metrics: {rd / 'metrics.json'}\naudit: {ap} ({len(audit)} items)\nhtml: {out}")


if __name__ == "__main__":
    main()
