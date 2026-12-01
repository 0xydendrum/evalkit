"""Blind probe: the same MC items with the question hidden, reported apart and never inside a score.

No GPU, no model, no dataset download: build_tasks is replaced by a stub for the catalog tests.
    .venv/bin/python -m pytest -q tests/test_blind.py
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "tests"))

from inspect_ai.dataset import MemoryDataset, Sample  # noqa: E402
from inspect_ai.model import ChatMessageSystem, ChatMessageUser  # noqa: E402

from evalkit import catalog, metrics, report  # noqa: E402
from evalkit import run as R  # noqa: E402
from test_evalkit import cli, synthetic_run  # noqa: E402


def stub_build_tasks(categories, length, reasoning="direct"):
    """One MC source with a str input, one with a chat-message input, one non-MC source."""
    mc_str = Sample(id="a1", input="What is 2+2?", choices=["3", "4", "5", "6"], target="B",
                    metadata={"evalkit_category": "c", "evalkit_source": "s_str"})
    mc_msg = Sample(id="b1", choices=["x", "y"], target="A", metadata={"evalkit_category": "c", "evalkit_source": "s_msg"},
                    input=[ChatMessageSystem(content="Answer with a letter."), ChatMessageUser(content="Which one?")])
    code = Sample(id="c1", input="write f()", target="pass", metadata={"evalkit_category": "c", "evalkit_source": "s_code"})
    out = []
    for key, x, mc in (("s_str", mc_str, True), ("s_msg", mc_msg, True), ("s_code", code, False)):
        out.append((NS(key="c"), catalog.Source(key=key, label=key, build=None, mc=mc),
                    NS(dataset=MemoryDataset([x], name=f"c.{key}"))))
    return out


class BlindTasks(unittest.TestCase):
    def setUp(self):
        with mock.patch.object(catalog, "build_tasks", stub_build_tasks):
            self.blind = catalog.build_blind_tasks(["c"], "quick")

    def test_non_mc_source_has_no_blind_task(self):
        self.assertEqual([s.key for _, s, _ in self.blind], ["s_str", "s_msg"])

    def test_str_input_hidden_rest_kept(self):
        t = self.blind[0][2]
        (x,) = list(t.dataset)
        self.assertEqual(x.input, catalog.BLIND_STEM)
        self.assertEqual((x.id, x.choices, x.target), ("a1", ["3", "4", "5", "6"], "B"))
        self.assertTrue(x.metadata["evalkit_blind"])
        self.assertEqual(x.metadata["evalkit_source"], "s_str")
        self.assertEqual(t.dataset.name, "c.s_str.blind")

    def test_message_input_hides_user_text_keeps_system(self):
        (x,) = list(self.blind[1][2].dataset)
        self.assertEqual([m.role for m in x.input], ["system", "user"])
        self.assertEqual(x.input[0].content, "Answer with a letter.")
        self.assertEqual(x.input[1].content, catalog.BLIND_STEM)
        self.assertEqual((x.id, x.choices, x.target), ("b1", ["x", "y"], "A"))

    def test_hiding_does_not_touch_the_original_sample(self):
        orig = stub_build_tasks(["c"], "quick")[0][2].dataset[0]
        catalog._hide_stem(orig)
        self.assertEqual(orig.input, "What is 2+2?")
        self.assertNotIn("evalkit_blind", orig.metadata)

    def test_no_user_message_is_an_error(self):
        with self.assertRaises(ValueError):
            catalog._hide_stem(Sample(id="z", input=[ChatMessageSystem(content="s")], choices=["a"], target="A"))


def blind_rows():
    """Two models, one source, 20 four-choice items, one item per sample id; m1 gets 9 right, m2 gets 5 right."""
    rows = []
    for m, right in (("m1", 9), ("m2", 5)):
        for i in range(20):
            rows.append({"model": m, "category": "c", "source": "s", "sample_id": str(i), "correct": i < right,
                         "n_choices": 4, "blind": True})
    return rows


class BlindSummary(unittest.TestCase):
    def test_wilson_vs_chance(self):
        by = {b["model"]: b for b in report.blind_summary(blind_rows())}
        b = by["m1"]
        self.assertEqual((b["n"], b["k"], b["chance"]), (20, 9, 0.25))
        lo, hi = report.wilson(9, 20)
        self.assertAlmostEqual(b["wilson_lo"], lo)
        self.assertAlmostEqual(lo, 0.2582, places=3)     # 9/20 = 45%: the interval just clears 25%
        self.assertTrue(b["above_chance"])
        self.assertFalse(by["m2"]["above_chance"])        # 5/20: the interval's low end is below 25%

    def test_chance_is_mean_of_inverse_choices(self):
        rows = [{"model": "m", "category": "c", "source": "s", "sample_id": str(i), "correct": False,
                 "n_choices": n, "blind": True} for i, n in enumerate((2, 4))]
        self.assertAlmostEqual(report.blind_summary(rows)[0]["chance"], (0.5 + 0.25) / 2)

    def test_errored_and_normal_rows_are_ignored(self):
        rows = blind_rows() + [{"model": "m1", "category": "c", "source": "s", "sample_id": "e", "correct": None,
                                "n_choices": 4, "blind": True},
                               {"model": "m1", "category": "c", "source": "s", "sample_id": "n", "correct": True,
                                "n_choices": 4}]
        b = {x["model"]: x for x in report.blind_summary(rows)}["m1"]
        self.assertEqual((b["n"], b["k"]), (20, 9))

    def test_items_solved_by_every_model(self):
        self.assertEqual(report.items_blind_solved(blind_rows()), [f"c/s/{i}" for i in sorted(range(5), key=str)])
        solo = [r for r in blind_rows() if r["model"] == "m1"]       # one model: its own right answers
        self.assertEqual(len(report.items_blind_solved(solo)), 9)


class BlindIsolated(unittest.TestCase):
    def make(self, tmp, blind):
        rd = Path(tmp)
        synthetic_run(rd, errors=True)
        rows = [json.loads(l) for l in (rd / "results.jsonl").read_text(encoding="utf-8").splitlines()]
        (rd / "results.jsonl").write_text("".join(json.dumps(dict(r, target="A", meta={}, retry=False)) + "\n" for r in rows),
                                          encoding="utf-8")        # the short fields metrics.py reads
        if blind:
            run = json.loads((rd / "run.json").read_text(encoding="utf-8"))
            src = next(iter(run["sources"]))
            cat = run["categories"][0]["key"]
            with open(rd / "results.jsonl", "a", encoding="utf-8") as f:
                for m in run["models"]:
                    for i in range(6):
                        f.write(json.dumps({"model": m["key"], "category": cat, "source": src, "sample_id": f"{cat}-{i}",
                                            "correct": True, "output_tokens": 9, "input_tokens": 9, "time_s": 1.0,
                                            "error": None, "answer": "A", "n_choices": 4, "retry": False, "lp": 0.9,
                                            "blind": True, "meta": {}}) + "\n")
        return rd

    def test_scores_and_metrics_ignore_blind_rows(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            ra, rb = self.make(a, False), self.make(b, True)
            run_a, rows_a = report.load(ra)
            run_b, rows_b = report.load(rb)
            self.assertGreater(len(rows_b), len(rows_a))
            self.assertEqual(report.summarize(run_a, rows_a), report.summarize(run_b, rows_b))
            ma, mb = metrics.compute(ra), metrics.compute(rb)
            self.assertEqual(json.dumps(ma[1], sort_keys=True, default=str), json.dumps(mb[1], sort_keys=True, default=str))

    def test_section_only_when_blind_rows(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            plain = report.render(self.make(a, False)).read_text(encoding="utf-8")
            blind = report.render(self.make(b, True)).read_text(encoding="utf-8")
        self.assertNotIn("Blind probe", plain)
        self.assertIn("Blind probe (question hidden)", blind)
        self.assertLess(blind.index("Model vs model"), blind.index("Blind probe (question hidden)"))
        self.assertIn("6/6", blind)

    def test_old_run_without_blind_key_unchanged(self):
        with tempfile.TemporaryDirectory() as a:
            rd = self.make(a, False)
            self.assertFalse(any("blind" in json.loads(l) for l in (rd / "results.jsonl").read_text().splitlines()))
            self.assertTrue(report.render(rd).exists())


class BlindRows(unittest.TestCase):
    def test_rows_from_logs_marks_blind_only(self):
        def sample(md):
            return NS(epoch=1, id=1, metadata=md, model_usage={}, error=None, messages=[], total_time=1.0, choices=["a", "b"],
                      input="p", target="A", output=NS(completion="x", choices=[]),
                      scores={"s": NS(value="C", answer="A", explanation=None)})
        base = {"evalkit_category": "c", "evalkit_source": "s"}
        (blind,) = R.rows_from_logs([NS(samples=[sample(dict(base, evalkit_blind=True))])], "m")
        (plain,) = R.rows_from_logs([NS(samples=[sample(base)])], "m")
        self.assertIs(blind["blind"], True)
        self.assertNotIn("blind", plain)


class BlindCli(unittest.TestCase):
    def test_flag_in_help(self):
        code, out, _ = cli("--help")
        self.assertEqual(code, 0)
        self.assertIn("--blind", out)


if __name__ == "__main__":
    unittest.main()
