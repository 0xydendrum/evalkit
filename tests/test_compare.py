"""2.4.0 loop 9: --compare (rerun stability). Same assertions as drydock/runs/ek24-compare/ctx/check_compare.py."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from evalkit import compare

W = Path(__file__).resolve().parents[1]


def mkrun(root, rid, results, version=2, models=("a", "b")):
    rd = Path(root) / rid
    rd.mkdir()
    run = {"run_id": rid, "models": [{"key": m, "label": m.upper()} for m in models],
           "categories": [{"key": "x", "label": "x", "version": version}], "sources": {"s": "S"}}
    (rd / "run.json").write_text(json.dumps(run))
    rows = [{"model": m, "category": "x", "source": "s", "sample_id": str(i), "correct": c}
            for m, cs in results.items() for i, c in enumerate(cs)]
    rows.append({"model": "a", "category": "x", "source": "s", "sample_id": "0", "correct": False, "blind": True})
    (rd / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rd



class RerunStability(unittest.TestCase):
    def test_compare(self):
        with tempfile.TemporaryDirectory() as tmp:
            T, F, N = True, False, None
            r1 = mkrun(tmp, "r1", {"a": [T, T, F, F, T, N], "b": [T, T, T, T, F, F]})
            r2 = mkrun(tmp, "r2", {"a": [T, F, F, F, T, T], "b": [T, T, T, T, F, F]})
            r3 = mkrun(tmp, "r3", {"a": [T, T, F, T, T, T]}, models=("a",))
            out = compare.compare([r1, r2])
            assert out["runs"] == ["r1", "r2"], out["runs"]
            assert out["catalog_mismatch"] == [], out
            a = next(m for m in out["models"] if m["model"] == "a")
            # item 5 is None in r1 -> left out; items 0-4: item 1 flips
            assert a["items"] == 5 and a["flips"] == 1 and a["flip_ids"] == ["x/s/1"], a
            assert abs(a["flip_rate"] - 0.2) < 1e-12 and a["acc"] == [0.6, 0.4], a
            assert abs(a["spread_pts"] - 20.0) < 1e-9, a
            b = next(m for m in out["models"] if m["model"] == "b")
            assert b["flips"] == 0 and b["spread_pts"] == 0.0 and b["acc"] == [4 / 6, 4 / 6], b
            # three runs: only models in every run; an item flips when its values are not all equal
            out3 = compare.compare([r1, r2, r3])
            assert [m["model"] for m in out3["models"]] == ["a"], out3
            a3 = out3["models"][0]
            assert a3["items"] == 5 and a3["flips"] == 2 and a3["flip_ids"] == ["x/s/1", "x/s/3"], a3
            # catalog versions that differ are named
            r4 = mkrun(tmp, "r4", {"a": [T] * 6}, version=3, models=("a",))
            assert compare.compare([r1, r4])["catalog_mismatch"] == ["x"]
            # text table: one line per model with items, accuracies, spread and flips
            txt = compare.text(out)
            assert "r1, r2" in txt and "a" in txt.lower(), txt
            assert "20.0" in txt and "1 (20.0%)" in txt, txt
            # CLI
            p = subprocess.run([sys.executable, "-m", "evalkit.run", "--compare", f"{r1},{r2}"], cwd=W, capture_output=True,
                               text=True, timeout=120)
            assert p.returncode == 0, p.stdout + p.stderr
            assert "1 (20.0%)" in p.stdout, p.stdout
            p = subprocess.run([sys.executable, "-m", "evalkit.run", "--compare", str(r1)], cwd=W, capture_output=True,
                               text=True, timeout=120)
            assert p.returncode == 2 and "at least two" in (p.stdout + p.stderr), p.stdout + p.stderr
            p = subprocess.run([sys.executable, "-m", "evalkit.run", "--compare", f"{r1},{tmp}/nope"], cwd=W,
                               capture_output=True, text=True, timeout=120)
            assert p.returncode != 0 and "results.jsonl" in (p.stdout + p.stderr), p.stdout + p.stderr


if __name__ == "__main__":
    unittest.main()
