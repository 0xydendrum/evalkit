CHAR_PX = 6.6          # rough width of one character at font-size 11


def _wrap2(label, max_px):
    """One or two lines; splits at the space nearest the middle, never inside a word."""
    if len(label) * CHAR_PX <= max_px or " " not in label:
        return [label]
    mid = len(label) / 2
    cut = min((i for i, ch in enumerate(label) if ch == " "), key=lambda i: abs(i - mid))
    return [label[:cut], label[cut + 1:]]


def _vbar_path(x, y, w, h, r=4):
    """Column with a rounded top (data end) and a square bottom (baseline)."""
    r = min(r, w / 2, h)
    return (f"M {x:.1f} {y + h:.1f} L {x:.1f} {y + r:.1f} Q {x:.1f} {y:.1f} {x + r:.1f} {y:.1f} "
            f"L {x + w - r:.1f} {y:.1f} Q {x + w:.1f} {y:.1f} {x + w:.1f} {y + r:.1f} L {x + w:.1f} {y + h:.1f} Z")


def _hbar_path(x, y, w, h, r=4):
    """Bar with a square left end (baseline) and a rounded right end (data end)."""
    r = min(r, h / 2, w)
    return (f"M {x:.1f} {y:.1f} L {x + w - r:.1f} {y:.1f} Q {x + w:.1f} {y:.1f} {x + w:.1f} {y + r:.1f} "
            f"L {x + w:.1f} {y + h - r:.1f} Q {x + w:.1f} {y + h:.1f} {x + w - r:.1f} {y + h:.1f} L {x:.1f} {y + h:.1f} Z")


def hbar_svg(items, width=800):
    """items: dicts with slot, label, value, text, tip and optional lo/hi (same units as value).
    Returns a complete <svg> sized to its rows."""
    if not items:
        return "<p class='muted'>Not measured.</p>"
    bar_h, gap, top, bottom = 20, 12, 8, 8
    left = max(120, min(340, 7.2 * max(len(i["label"]) for i in items) + 16))
    right = 8 + 8 * max(len(i["text"]) for i in items) + 8
    vmax = max(max(i["value"], i.get("hi") or 0) for i in items) or 1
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


def generate_category_bars_svg(data, categories, model_keys):
    width, left, right, top = 800, 44, 12, 14
    plot_h = 300
    labels = [c["label"] for c in categories]
    n_models, n_groups = len(model_keys), max(1, len(categories))
    group_w = (width - left - right) / n_groups
    gap = 2
    bar_w = max(2.0, min(24.0, (group_w * 0.72 - gap * (n_models - 1)) / max(1, n_models)))   # >= 28% of the group stays air
    lines_needed = max(len(_wrap2(lab, group_w - 6)) for lab in labels) if labels else 1
    bottom = 14 + 14 * lines_needed
    height = top + plot_h + bottom
    base = top + plot_h
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    for pct in (0, 25, 50, 75, 100):
        y = base - pct / 100 * plot_h
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="var(--grid)" stroke-width="1"/>'
                   f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" fill="var(--muted)" font-size="11">{pct}%</text>')
    for g, cat in enumerate(categories):
        span = n_models * bar_w + (n_models - 1) * gap
        x0 = left + g * group_w + (group_w - span) / 2
        for m, mk in enumerate(model_keys):
            mt = data["model_cat_metrics"][mk][cat["key"]]
            n, k = mt["n"], mt["k"]
            acc = k / n if n else 0.0
            lo, hi = mt["wilson_lo"], mt["wilson_hi"]
            x = x0 + m * (bar_w + gap)
            h = max(1.0, acc * plot_h)
            tip = (f"{data['models'][m]['label']} · {cat['label']}: {k}/{n} correct "
                   f"({acc * 100:.1f}%, 95% CI {lo * 100:.1f}–{hi * 100:.1f}%)")
            out.append(f'<path d="{_vbar_path(x, base - h, bar_w, h)}" fill="var(--s{m})" tabindex="0" '
                       f'data-tip="{html.escape(tip, quote=True)}"/>')
            cx, ylo, yhi = x + bar_w / 2, base - lo * plot_h, base - hi * plot_h
            out.append(f'<line x1="{cx:.1f}" y1="{ylo:.1f}" x2="{cx:.1f}" y2="{yhi:.1f}" stroke="var(--ink2)" stroke-width="1"/>'
                       f'<line x1="{cx - 3:.1f}" y1="{ylo:.1f}" x2="{cx + 3:.1f}" y2="{ylo:.1f}" stroke="var(--ink2)" stroke-width="1"/>'
                       f'<line x1="{cx - 3:.1f}" y1="{yhi:.1f}" x2="{cx + 3:.1f}" y2="{yhi:.1f}" stroke="var(--ink2)" stroke-width="1"/>')
        cx = left + g * group_w + group_w / 2
        tsp = "".join(f'<tspan x="{cx:.1f}" dy="{0 if i == 0 else 14}">{html.escape(t)}</tspan>'
                      for i, t in enumerate(_wrap2(cat["label"], group_w - 6)))
        out.append(f'<text x="{cx:.1f}" y="{base + 18}" text-anchor="middle" fill="var(--ink2)" font-size="11">{tsp}</text>')
    out.append("</svg>")
    return "\n".join(out)


def generate_overall_accuracy_svg(data, model_keys, models):
    items = []
    for i, mk in enumerate(model_keys):
        mo = data["model_overall"][mk]
        a, lo, hi = mo["accuracy"] * 100, mo["wilson_lo"] * 100, mo["wilson_hi"] * 100
        items.append({"slot": i, "label": data["models"][i]["label"], "value": a, "lo": lo, "hi": hi,
                      "text": f"{a:.1f}%",
                      "tip": f"{data['models'][i]['label']}: {mo['k']}/{mo['n']} correct ({a:.1f}%, 95% CI {lo:.1f}–{hi:.1f}%)"})
    return hbar_svg(items)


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
