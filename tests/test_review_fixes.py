"""2.4.0: fixes from the independent (Claude Fable 5.2) review of the 2.4 diff, one test per finding."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, scorer

from evalkit import audit, catalog, listing, lpcheck, report, stats
from evalkit import run as R
from evalkit.scorers import last_number, strict_equal
from tests.test_lpcheck import Fake, reply


@scorer(metrics=[accuracy()])
def broken_with_infra_blip():
    """Passes every non-empty reply; one reference sample also hits a sandbox error (the review's audit hole)."""
    async def score(state, target):
        text = state.output.completion or ""
        if state.sample_id == "q0" and text.strip().endswith(target.text):
            raise RuntimeError("sandbox exec failed: container exited")
        return Score(value=CORRECT if text.strip() else INCORRECT, answer=text)
    return score


class ReviewFixes(unittest.TestCase):
    def test_bbh_strict_accepts_formatting_of_a_correct_answer(self):
        for r, k in [("**ANSWER:** 5", "5"), ("ANSWER: **5**", "5"), ("ANSWER: `>`", "ANSWER: >"), ('ANSWER: "5"', "5"),
                     ("ANSWER: $5$", "5"), ("ANSWER: 5,", "5"), ("ANSWER: )]}", ") ] }")]:
            self.assertTrue(strict_equal(r, k)[0], r)
        for r, k in [("ANSWER: 15", "5"), ("**ANSWER:** 15", "5"), ("ANSWER: ) ]", ") ] }"), ("ANSWER: 5..", "5")]:
            self.assertFalse(strict_equal(r, k)[0], r)

    def test_numeric_trailing_comma(self):
        self.assertEqual(str(last_number("ANSWER: 18,")), "18")

    def test_audit_infra_error_does_not_hide_violations(self):
        samples = [Sample(id=f"q{i}", input=f"What is {i}+40?", target=str(40 + i)) for i in range(3)]
        task = Task(dataset=MemoryDataset(samples, name="fake_broken"), scorer=broken_with_infra_blip(), name="fake_broken")
        with tempfile.TemporaryDirectory() as tmp:
            res = audit.audit(["fakecat"], "quick", out_dir=tmp, quiet=True,
                              built=[(catalog.Category("fakecat", "Fake", "fake"),
                                      catalog.Source("fake_broken", "Fake", build=None), task)],
                              recipes={"fake_broken": "answer_line"})
        self.assertEqual(res["sources"][0]["status"], "defect")
        self.assertEqual(res["summary"]["defects"], 1)

    def test_error_kind_reads_the_exception_type_not_the_prompt(self):
        def kind(msg, tb=""):
            s = NS(error=NS(message=msg, traceback=tb))
            return R.error_kind(s, None)
        self.assertEqual(kind("ModelGenerateError: 400 ... 'Who was the top scorer of the 2014 World Cup?'"), "server")
        self.assertEqual(kind("ModelGenerateError: 400 ... 'Which command lists running Docker containers?'"), "server")
        self.assertEqual(kind("ValueError: bad value", 'File "/x/inspect_ai/scorer/_match.py", line 3'), "grader")
        self.assertEqual(kind("RuntimeError: exec failed", 'File "/x/inspect_ai/util/_sandbox/docker.py", line 9'), "sandbox")

    def test_remote_rejects_one_url_for_two_models(self):
        with self.assertRaises(SystemExit):
            R.parse_remote("qwen35-4b=http://h:1,inkling2-mini=http://h:1")

    def test_few_sources_use_an_item_bootstrap(self):
        run = {"models": [{"key": k, "label": k, "wall_s": 1} for k in "ab"], "categories": [{"key": "x", "label": "x"}],
               "sources": {"s": ""}, "palette": {}}
        rows = [r for i in range(50) for r in (
            {"model": "a", "category": "x", "source": "s", "sample_id": str(i), "correct": i % 10 != 0},
            {"model": "b", "category": "x", "source": "s", "sample_id": str(i), "correct": i % 2 == 0})]
        e = report.summarize(run, rows)["pairwise_results"][0]
        self.assertEqual(e["ci_unit"], "item")
        self.assertLess(e["ci"][0], e["ci"][1])        # one source no longer collapses the interval to a point

    def test_probe_survives_a_reply_without_choices(self):
        f = Fake([{"choices": [], "usage": {}}])
        try:
            r = lpcheck.probe(f.port, n=2)
        finally:
            f.close()
        self.assertFalse(r["ok"])
        self.assertIn("unreadable reply", r["why"][0])

    def test_probe_sees_raw_logprob_drift_the_confidence_hides(self):
        f = Fake([reply(top={"C": -0.001, "A": -7.5}), reply(top={"C": -0.001, "A": -6.3})])
        try:
            r = lpcheck.probe(f.port, n=4)
        finally:
            f.close()
        self.assertLess(r["conf_spread"], lpcheck.TOLERANCE)
        self.assertAlmostEqual(r["lp_drift"], 1.2, places=3)
        self.assertFalse(r["ok"])

    def test_estimates_ignore_remote_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp) / "r1"
            rd.mkdir()
            (rd / "run.json").write_text(json.dumps({"items_per_category": 20, "categories": [{"key": "math"}],
                                                     "models": [{"key": "qwen35-4b", "wall_s": 9999, "remote": "http://h:1"}]}))
            ratio, seen = listing._learned(["qwen35-4b"], runs_dir=tmp)
        self.assertEqual(ratio["qwen35-4b"], 1.0)


if __name__ == "__main__":
    unittest.main()
