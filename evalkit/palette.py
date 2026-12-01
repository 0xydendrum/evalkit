"""Chart colours from Sanzo Wada's "A Dictionary of Color Combinations" (1933), checked by the data-viz rules.

Rule guide:
  1. Every series colour comes from Wada's book: one of his 348 combinations, or two combinations that share a colour
     (a chain), so a 5+ series palette still traces back to numbered combinations.
  2. Every colour must pass the categorical checks for its mode (vendor/validate_palette.py, the data-viz skill's
     validator): OKLCH lightness band, chroma >= 0.10, 3:1 contrast vs the chart surface.
  3. Order: the subset and order with the largest worst-case adjacent colour-blind separation (protan/deutan, OKLab
     x100), with every adjacent pair >= 15 under normal vision. The final palette is re-run through validate().
  4. Light and dark modes are searched separately (dark is its own selection, not a flip). Slot i means the same
     entity in both modes, so a model keeps its slot everywhere.

  python -m evalkit.palette 5            # search, validate, write evalkit/data/palette-5.json
Data: mattdesl/dictionary-of-colour-combinations (MIT), compiled from the book by D. Blodorn Kim.
"""
import itertools
import json
import sys
from pathlib import Path

from .vendor import validate_palette as vp

DATA = Path(__file__).with_name("data")
SURFACE = {"light": "#fcfcfb", "dark": "#1a1a19"}


def wada():
    colors = json.loads((DATA / "wada_colors.json").read_text(encoding="utf-8"))
    combos = {}
    for c in colors:
        for k in c["combinations"]:
            combos.setdefault(k, []).append(c["hex"])
    names = {c["hex"]: c["name"] for c in colors}
    return colors, combos, names


def usable(hexes, mode):
    lo, hi = vp.BAND[mode]
    out = []
    for h in hexes:
        L, C = vp.oklch(h)
        if lo <= L <= hi and C >= vp.CHROMA_FLOOR and vp.contrast(h, SURFACE[mode]) >= vp.CONTRAST_MIN:
            out.append(h)
    return out


def best_order(cands, n, cvd, nor):
    """Max over n-subsets and orders of the min adjacent CVD dE, with every adjacent normal dE >= floor."""
    best = None
    for sub in itertools.combinations(cands, n):
        for perm in itertools.permutations(sub):
            if perm[0] > perm[-1]:          # a path and its reverse score the same
                continue
            worst, ok = 99.0, True
            for a, b in zip(perm, perm[1:]):
                if nor[a, b] < vp.NORMAL_FLOOR:
                    ok = False
                    break
                worst = min(worst, cvd[a, b])
            if ok and (best is None or worst > best[0]):
                best = (worst, perm)
    return best


def search(n, mode):
    _, combos, names = wada()
    pool = sorted({h for v in combos.values() for h in v})
    cvd, nor = {}, {}
    for a in pool:
        for b in pool:
            if a != b:
                cvd[a, b] = min(vp.deltaE(a, b, "protan"), vp.deltaE(a, b, "deutan"))
                nor[a, b] = vp.deltaE(a, b)
    keys = sorted(combos)
    unions = {}
    for i in keys:                                         # single combinations first (preferred when they suffice)
        u = frozenset(usable(combos[i], mode))
        if len(u) >= n:
            unions.setdefault(u, (i,))
    for i, j in itertools.combinations(keys, 2):          # chains: two combinations that share a colour
        if set(combos[i]) & set(combos[j]):
            u = frozenset(usable(combos[i] + combos[j], mode))
            if len(u) >= n and u not in unions:
                unions[u] = (i, j)
    best = None
    for u, src in unions.items():
        r = best_order(sorted(u), n, cvd, nor)
        if r and (best is None or (r[0], -len(src)) > (best[0], -len(best[2]))):
            best = (r[0], r[1], src)
    if not best:
        raise SystemExit(f"no Wada palette of {n} passes the {mode} checks")
    worst, perm, src = best
    report, ok = vp.validate(list(perm), mode, SURFACE[mode])
    return {"mode": mode, "surface": SURFACE[mode], "colors": list(perm), "names": [names[h] for h in perm],
            "wada_combinations": list(src), "worst_adjacent_cvd_dE": round(worst, 1), "validator_ok": ok,
            "validator": [[r[0], r[1], r[2]] for r in report]}


def build(n):
    out = {"n": n, "rule": "Wada combination or 2-combination chain; data-viz six checks; max worst adjacent CVD dE",
           "light": search(n, "light"), "dark": search(n, "dark")}
    (DATA / f"palette-{n}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def extend_mode(base, mode):
    """Add one colour to an existing palette without moving the others (slot i keeps its entity across reports).
    A 6th colour cannot clear every pairwise floor in the dark band (2026-11-19: every usable Wada colour sits within
    8.2 normal dE of one of the 5), so the pick is: any Wada combination's usable colour (combinations sharing a colour
    with the base's are preferred on ties), adjacent to the last slot by >= the normal floor, maximising the worst
    normal-vision distance to every existing slot, then the worst CVD distance. The validator reports the result."""
    _, combos, names = wada()
    cur = list(base["colors"])
    src = list(base["wada_combinations"])
    linked = set().union(*(combos[k] for k in src))
    best = None
    for k, hexes in sorted(combos.items()):
        for h in usable(hexes, mode):
            if h in cur or vp.deltaE(h, cur[-1]) < vp.NORMAL_FLOOR:
                continue
            nor = min(vp.deltaE(h, c) for c in cur)
            cvd = min(min(vp.deltaE(h, c, "protan"), vp.deltaE(h, c, "deutan")) for c in cur)
            key = (round(nor, 1), round(cvd, 1), bool(set(hexes) & linked))
            if best is None or key > best[0]:
                best = (key, h, k)
    if not best:
        raise SystemExit(f"no Wada colour extends the {mode} palette")
    (nor, cvd, _), h, k = best
    colors = cur + [h]
    report, ok = vp.validate(colors, mode, SURFACE[mode])
    return {"mode": mode, "surface": SURFACE[mode], "colors": colors, "names": base["names"] + [names[h]],
            "wada_combinations": src + [k], "worst_adjacent_cvd_dE": round(min(base["worst_adjacent_cvd_dE"], cvd), 1),
            "added_worst_normal_dE_to_all": nor, "added_worst_cvd_dE_to_all": cvd,
            "validator_ok": ok, "validator": [[r[0], r[1], r[2]] for r in report], "extended_from": len(cur)}


def extend(n):
    """palette-n from palette-(n-1): same first n-1 slots, one chained Wada colour added per mode."""
    base = load(n - 1)
    out = {"n": n, "rule": base["rule"] + f"; slot {n} added by extend() (chain + max worst CVD dE to all slots)",
           "light": extend_mode(base["light"], "light"), "dark": extend_mode(base["dark"], "dark")}
    (DATA / f"palette-{n}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def load(n):
    p = DATA / f"palette-{n}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    if (DATA / f"palette-{n - 1}.json").exists():
        return extend(n)        # keep the existing slots stable when a model is added
    try:
        return build(n)
    except SystemExit:          # no searched palette this size passes (dark band from 6): grow the next smaller one
        if n == 1:
            raise
        return extend(n)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    res = build(n)
    for mode in ("light", "dark"):
        r = res[mode]
        print(f"{mode}: combos {r['wada_combinations']}  worst adjacent CVD dE {r['worst_adjacent_cvd_dE']}  "
              f"validator_ok={r['validator_ok']}")
        for h, nm in zip(r["colors"], r["names"]):
            print(f"   {h}  {nm}")
        for name, state, detail in r["validator"]:
            print(f"   [{state}] {name}: {detail}")
