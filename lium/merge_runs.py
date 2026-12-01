"""Combine runs that split one catalog's models across machines (2.4.0: Inkling on a Lium pod, Qwen on the PC), so the
report can pair them. The runs must share the catalog, length and item set; that is checked, not assumed.

    .venv/bin/python lium/merge_runs.py runs/A runs/B --out runs/C [--rescore-bbh]
    .venv/bin/python -m evalkit.run --report runs/C --publish

--rescore-bbh re-scores bbh exact-match/dyck rows from their stored replies with the current scorers.strict_equal (a
run that started before a bbh scorer fix); every changed row is listed in run.json "merge.rescored".
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evalkit import palette  # noqa: E402
from evalkit.scorers import strict_equal  # noqa: E402


def jl(p):
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rescore-bbh", action="store_true")
    a = ap.parse_args()
    dirs, out = [Path(d) for d in a.runs], Path(a.out)
    runs = [json.loads((d / "run.json").read_text(encoding="utf-8")) for d in dirs]
    cats = [[(c["key"], c.get("version", 1)) for c in r["categories"]] for r in runs]
    assert all(c == cats[0] for c in cats), f"catalogs differ: {cats}"
    assert len({str(r["length"]) for r in runs}) == 1, "lengths differ"
    models, rows, items = [], [], []
    for d, r in zip(dirs, runs):
        keep = [m for m in r["models"] if not m.get("error")]
        assert not {m["key"] for m in keep} & {m["key"] for m in models}, f"model in two runs: {d}"
        keys = {m["key"] for m in keep}
        models += keep
        rows += [x for x in jl(d / "results.jsonl") if x["model"] in keys]
        items += [x for x in jl(d / "items.jsonl") if x["model"] in keys]
    per_model = {}
    for x in rows:
        if not x.get("blind"):
            per_model.setdefault(x["model"], set()).add((x["category"], x["source"], x["sample_id"]))
    sets = list(per_model.values())
    assert all(s == sets[0] for s in sets), "item sets differ between models: " + str({k: len(v) for k, v in per_model.items()})
    rescored = []
    if a.rescore_bbh:
        text = {(i["model"], i["category"], i["source"], i["sample_id"]): i for i in items}
        for x in rows:
            kind = (x.get("meta") or {}).get("dataset_type", "").upper()
            if x["source"] != "bbh" or x.get("blind") or kind not in ("EXACT_MATCH", "DYCK") or x["correct"] is None:
                continue
            it = text.get((x["model"], x["category"], x["source"], x["sample_id"]))
            if not it:
                continue
            ok = strict_equal(it["output"] or "", it["target"] or "")[0]
            if ok != x["correct"]:
                rescored.append({"model": x["model"], "sample_id": x["sample_id"], "was": x["correct"], "now": ok})
                x["correct"] = ok
    out.mkdir(parents=True, exist_ok=False)
    base = dict(runs[0])
    pal = palette.load(len(models))
    base.update(run_id=out.name, models=models, planned_models=[m["key"] for m in models], skipped=[],
                status="finished", palette={m: {k: pal[m][k] for k in ("surface", "colors", "names", "wada_combinations")}
                                            for m in ("light", "dark")},
                sources={k: v for r in runs for k, v in r["sources"].items()},
                blind=any(r.get("blind") for r in runs),
                remote={k: v for r in runs for k, v in (r.get("remote") or {}).items()},
                merge={"from": [r["run_id"] for r in runs], "code": [r.get("code") for r in runs],
                       "rescored_bbh": a.rescore_bbh, "rescored": rescored})
    (out / "run.json").write_text(json.dumps(base, indent=1), encoding="utf-8")
    (out / "results.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    (out / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items), encoding="utf-8")
    for d in dirs:
        for p in d.glob("server-*.log"):
            shutil.copy(p, out / p.name)
        if (d / "logs").is_dir():
            shutil.copytree(d / "logs", out / "logs", dirs_exist_ok=True)
    print(f"{out}: {len(models)} models, {len(rows)} rows, {len(sets[0])} shared items; bbh rows re-scored: {len(rescored)}")
    for r in rescored:
        print(f"  {r['model']} bbh/{r['sample_id']}: {r['was']} -> {r['now']}")


if __name__ == "__main__":
    main()
