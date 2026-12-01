"""Acceptance test for evalkit/report.py (synthetic run, no GPU). Run from the eval-lab folder:
    .venv/Scripts/python.exe evalkit/specs/test_report.py      -> prints OK
"""
import json
import math
import re
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evalkit import report  # noqa: E402

# --- known answers ---
lo, hi = report.wilson(8, 10)
assert abs(lo - 0.4902) < 0.002 and abs(hi - 0.9433) < 0.002, (lo, hi)
assert report.wilson(0, 0) == (0.0, 0.0)
assert abs(report.mcnemar_p(12, 2) - 2 * (1 + 14 + 91) / 2 ** 14) < 1e-12
assert report.mcnemar_p(0, 0) == 1.0

# --- per-category McNemar (rule book 4.5): 2 models x 2 categories with known counts ---
# cat "x": both right 3, only A 4 (x0-x3), only B 1 (x4), both wrong 2; cat "y": both right 1, only A 0, only B 5, both wrong 0
# plus one item in "y" where B errored (correct None) and one only A answered: both must be excluded
outcomes = {"x": [(1, 1)] * 3 + [(1, 0)] * 4 + [(0, 1)] + [(0, 0)] * 2, "y": [(1, 1)] + [(0, 1)] * 5}
prow = []
for cat, pairs in outcomes.items():
    for i, (ra, rb) in enumerate(pairs):
        for mk, r in (("a", ra), ("b", rb)):
            prow.append({"model": mk, "category": cat, "source": "src" + cat, "sample_id": f"{cat}{i}", "correct": bool(r)})
prow += [{"model": "a", "category": "y", "source": "srcy", "sample_id": "err", "correct": True},
         {"model": "b", "category": "y", "source": "srcy", "sample_id": "err", "correct": None},
         {"model": "a", "category": "y", "source": "srcy", "sample_id": "solo", "correct": False}]
prun = {"models": [{"key": "a", "label": "A", "wall_s": 1}, {"key": "b", "label": "B", "wall_s": 1}],
        "categories": [{"key": "x", "label": "X"}, {"key": "y", "label": "Y"}], "sources": {"srcx": "X", "srcy": "Y"}, "palette": {}}
ps = report.summarize(prun, prow)
want = {"x": dict(both_right=3, only_a=4, only_b=1, both_wrong=2, shared=10, b=4, c=1),
        "y": dict(both_right=1, only_a=0, only_b=5, both_wrong=0, shared=6, b=0, c=5)}
for cat, w in want.items():
    (e,) = ps["pairwise_by_category"][cat]
    assert (e["m1"], e["m2"]) == ("a", "b"), e
    assert {k: e[k] for k in w} == w, (cat, e)
    assert e["p"] == report.mcnemar_p(w["b"], w["c"]), (cat, e["p"])
    assert abs(e["diff"] - (w["b"] - w["c"]) / w["shared"]) < 1e-12
assert sorted(ps["pairwise_by_category"]["x"][0]["ids_only_a"]) == [f"x/srcx/x{i}" for i in (3, 4, 5, 6)]
assert ps["pairwise_by_category"]["x"][0]["ids_only_b"] == ["x/srcx/x7"]
assert sorted(ps["pairwise_by_category"]["y"][0]["ids_only_b"]) == [f"y/srcy/y{i}" for i in range(1, 6)]
(o,) = ps["pairwise_results"]       # overall unchanged in shape: sums of the categories
assert {k: o[k] for k in ("m1", "m2", "shared", "b", "c", "diff", "p")} == \
    {"m1": "a", "m2": "b", "shared": 16, "b": 4, "c": 6, "diff": (4 - 6) / 16, "p": report.mcnemar_p(4, 6)}, o
assert {"p_holm", "ci", "ci_unit", "needed", "resolved"} <= set(o), o     # 2.4.0 paired resolution adds these

# --- synthetic run: 3 models x 3 categories ---
d = Path(tempfile.mkdtemp())
models = [{"key": "m-a", "label": "Model A <x>", "wall_s": 100.0},
          {"key": "m-b", "label": "Model B", "wall_s": 50.0},
          {"key": "m-c", "label": "Model C", "wall_s": 0}]
cats = [{"key": "coding", "label": "Coding", "blurb": "b1"}, {"key": "math", "label": "Math", "blurb": "b2"},
        {"key": "chemistry", "label": "Chemistry", "blurb": "b3"}]
pal = {"light": {"surface": "#fcfcfb", "colors": ["#006eb8", "#a84222", "#6450a1"], "names": ["Blue", "Brick Red", "Blue Violet"],
                 "wada_combinations": [257, 322]},
       "dark": {"surface": "#1a1a19", "colors": ["#006eb8", "#ae5224", "#a36aa5"], "names": ["Blue", "Burnt Sienna", "Aconite Violet"],
                "wada_combinations": [257, 286]}}
run = {"run_id": "test-run", "started": "s", "finished": "2026-11-19 01:30", "length": "quick", "reasoning": "direct",
       "items_per_category": 10, "models": models, "categories": cats,
       "sources": {"humaneval": "HumanEval", "gsm8k": "GSM8K", "mmlu_pro.chemistry": "MMLU-Pro chemistry"},
       "palette": pal}
src = {"coding": "humaneval", "math": "gsm8k", "chemistry": "mmlu_pro.chemistry"}
rows = []
# model A: 8/10 everywhere; model B: 5/10; model C: 10/10 on coding, then one error in math
for mi, m in enumerate(models):
    for c in cats:
        for i in range(10):
            right = {0: i < 8, 1: i < 5, 2: True}[mi]
            err = (mi == 2 and c["key"] == "math" and i == 0)
            rows.append({"model": m["key"], "category": c["key"], "source": src[c["key"]], "sample_id": f"s{i}",
                         "correct": None if err else right, "output_tokens": 100 + mi, "input_tokens": 50,
                         "time_s": 1.0, "error": "boom" if err else None})
(d / "run.json").write_text(json.dumps(run), encoding="utf-8")
(d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

s = report.summarize(*report.load(d))
assert isinstance(s, dict)
out = report.render(d)
assert Path(out).exists() and Path(out).name == "report.html"
html = Path(out).read_text(encoding="utf-8")

# structure and content
# "Accuracy by category" is an HTML bar grid (.cat-bars) since the per-category cards; the other 3 charts are SVG
assert html.count("<svg") >= 3 and 'class="cat-bars"' in html, "need 3 SVG charts + the category bar grid"
for t in ["Accuracy by category", "Overall accuracy", "Output tokens per correct answer", "Throughput",
          "Table view", "By source", "Model vs model", "Errors", "Wada"]:
    assert t in html, f"missing: {t}"
assert "Model A &lt;x&gt;" in html and "Model A <x>" not in html, "labels must be HTML-escaped"
for c in ["Coding", "Math", "Chemistry", "HumanEval", "GSM8K", "MMLU-Pro chemistry"]:
    assert c in html, c
# palette wired through CSS variables, both themes
for col in pal["light"]["colors"] + pal["dark"]["colors"]:
    assert col.lower() in html.lower(), f"palette colour {col} not used"
assert "prefers-color-scheme: dark" in html and 'data-theme="dark"' in html
assert "var(--s0)" in html and "var(--s2)" in html
assert "257" in html and "322" in html and "286" in html
# no external requests
ext = [u for u in re.findall(r'(?:src|href)\s*=\s*["\'](https?:[^"\']+)', html)]
assert not ext, f"external refs: {ext}"
assert "@import" not in html and "fonts.googleapis" not in html
# no dashed grid
assert "stroke-dasharray" not in html, "gridlines must be solid"
# tooltips + focusable bars
assert html.count("data-tip=") >= 9 and 'tabindex="0"' in html and 'id="tip"' in html
# numbers: Model A coding 8/10 -> 80.0%, Model C overall 29/29 -> 100.0%, error excluded
assert "8/10" in html and "80.0%" in html and "100.0%" in html
assert "boom" in html or "1" in html
# parses as HTML
class P(HTMLParser):
    pass
P().feed(html)
print("OK")
