"""2.4.0 loop 6: paired resolution (Holm, paired cluster bootstrap, items needed) and the model-vs-model table.
Same assertions as the editloop acceptance check (drydock/runs/ek24-stats/ctx/check_stats.py)."""
import json
import tempfile
import unittest
from pathlib import Path

from evalkit import report, stats


class PairedResolution(unittest.TestCase):
    def test_paired_resolution(self):

        # 1. holm: adjusted p-values in input order, monotone, capped at 1
        assert stats.holm([]) == []
        assert [round(x, 10) for x in stats.holm([0.01, 0.04, 0.03])] == [0.03, 0.06, 0.06], stats.holm([0.01, 0.04, 0.03])
        assert stats.holm([0.5, 0.9]) == [1.0, 1.0], stats.holm([0.5, 0.9])
        assert stats.holm([0.2]) == [0.2]

        # 2. items_needed(b, c, n): Connor (1987) paired sample size for McNemar, alpha 0.05 two-sided, power 0.8
        assert stats.items_needed(30, 10, 200) == 155, stats.items_needed(30, 10, 200)
        assert stats.items_needed(5, 3, 40) == 626, stats.items_needed(5, 3, 40)
        assert stats.items_needed(12, 2, 100) == 108, stats.items_needed(12, 2, 100)
        assert stats.items_needed(4, 4, 50) is None          # no gap: no sample size resolves it
        assert stats.items_needed(0, 0, 0) is None

        # 3. paired_bootstrap_diff(pairs, b=2000, seed=20261119): pairs = [(a_correct, b_correct, cluster)], resample clusters
        same = [(True, True, "s1"), (False, False, "s2"), (True, True, "s3")]
        assert stats.paired_bootstrap_diff(same) == (0.0, 0.0), stats.paired_bootstrap_diff(same)
        alla = [(True, False, f"s{i % 3}") for i in range(9)]
        assert stats.paired_bootstrap_diff(alla) == (1.0, 1.0), stats.paired_bootstrap_diff(alla)
        mixed = [(i % 2 == 0, i % 3 == 0, f"s{i % 7}") for i in range(60)]  # % 7: clusters differ (% 5 made every cluster identical)
        lo, hi = stats.paired_bootstrap_diff(mixed)
        obs = sum(a for a, _, _ in mixed) / 60 - sum(b for _, b, _ in mixed) / 60
        assert lo <= obs <= hi and lo < hi, (lo, obs, hi)
        assert stats.paired_bootstrap_diff(mixed) == (lo, hi)          # same seed, same interval
        assert stats.paired_bootstrap_diff([]) == (0.0, 0.0)

        # 4. resolved(p_holm, lo, hi): only when the Holm p < 0.05 AND the interval excludes 0
        assert stats.resolved(0.01, 0.02, 0.2) is True
        assert stats.resolved(0.01, -0.2, -0.02) is True
        assert stats.resolved(0.01, -0.01, 0.2) is False
        assert stats.resolved(0.2, 0.02, 0.2) is False

        # 5. report.summarize adds p_holm, ci, needed, resolved to every overall pairwise entry
        run = {"models": [{"key": k, "label": k.upper(), "wall_s": 1} for k in "abc"],
               "categories": [{"key": "x", "label": "x"}], "sources": {f"s{i}": "" for i in range(8)}, "palette": {}}
        rows = []
        for i in range(80):
            src = f"s{i % 8}"      # 8 sources, effects spread evenly over them (4 sources with opposite effects -> wide CI)
            rows += [{"model": "a", "category": "x", "source": src, "sample_id": str(i), "correct": i % 10 != 0},
                     {"model": "b", "category": "x", "source": src, "sample_id": str(i), "correct": i % 5 in (0, 1)},
                     {"model": "c", "category": "x", "source": src, "sample_id": str(i), "correct": i % 5 in (0, 1) and i % 12 != 0}]
        out = report.summarize(run, rows)
        pr = out["pairwise_results"]
        assert len(pr) == 3
        ps = [e["p"] for e in pr]
        for e, ph in zip(pr, stats.holm(ps)):
            assert abs(e["p_holm"] - ph) < 1e-12, (e, ph)
            assert isinstance(e["ci"], tuple) and len(e["ci"]) == 2 and e["ci"][0] <= e["diff"] <= e["ci"][1], e
            assert e["needed"] == stats.items_needed(e["b"], e["c"], e["shared"]), e
            assert e["resolved"] == stats.resolved(e["p_holm"], *e["ci"]), e
        ab = next(e for e in pr if (e["m1"], e["m2"]) == ("a", "b"))
        assert ab["resolved"] is True, ab                  # 72 vs 32 of 80: resolved
        bc = next(e for e in pr if (e["m1"], e["m2"]) == ("b", "c"))
        assert bc["b"] == 3 and bc["c"] == 0 and bc["resolved"] is False, bc   # 3 discordant: unresolved
        # the per-category entries keep their old keys (the same-score strip reads them) and need no new ones
        assert "p" in out["pairwise_by_category"]["x"][0]

        # 6. the rendered model-vs-model table shows the new columns
        with tempfile.TemporaryDirectory() as tmp:
            import json
            rd = Path(tmp)
            from evalkit import palette
            pal = palette.load(3)
            pal = {m: {k: pal[m][k] for k in ("surface", "colors", "names", "wada_combinations")} for m in ("light", "dark")}
            (rd / "run.json").write_text(json.dumps(run | {"run_id": "t", "length": "quick", "items_per_category": 80,
                                                           "palette": pal}))
            (rd / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            page = report.render(rd).read_text()
        for col in ("<th>Holm p</th>", "<th>95% CI (pts)</th>", "<th>Items to resolve</th>", "<th>Verdict</th>"):
            assert col in page, col
        assert "unresolved" in page and "resolved" in page


if __name__ == "__main__":
    unittest.main()
