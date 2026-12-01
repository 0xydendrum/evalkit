"""Scorer self-audit tests (evalkit/audit.py): no GPU, no model, no Docker, no dataset download.

Run from the lab folder:
    .venv/bin/python -m pytest -q tests/test_audit.py
Each audit() call runs a tiny Inspect eval on the mockllm model with fake sources, so a call takes a couple of seconds.
"""
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

from inspect_ai import Task  # noqa: E402
from inspect_ai.dataset import MemoryDataset, Sample  # noqa: E402
from inspect_ai.scorer import CORRECT, INCORRECT, Score, accuracy, choice, scorer  # noqa: E402

from evalkit import audit, catalog, fresh  # noqa: E402


@scorer(metrics=[accuracy()])
def always_correct():
    async def score(state, target):
        return Score(value=CORRECT, answer="anything")
    return score


@scorer(metrics=[accuracy()])
def never_matches():
    async def score(state, target):
        return Score(value=INCORRECT, answer="nothing")
    return score


@scorer(metrics=[accuracy()])
def accepts_empty():
    """Right except that an empty reply counts as correct (a 'no leak' style check that forgot the empty case)."""
    async def score(state, target):
        text = state.output.completion or ""
        ok = not text.strip() or text.strip().endswith(target.text)
        return Score(value=CORRECT if ok else INCORRECT, answer=text)
    return score


def run_audit(scorer_obj, samples, key="fake", family="answer_line", sandbox=None):
    """Audit one fake source; returns (the source's result row, the whole result)."""
    task = Task(dataset=MemoryDataset(samples, name=key), scorer=scorer_obj, name=key)
    src = catalog.Source(key, "Fake", build=None)
    cat = catalog.Category("fakecat", "Fake", "fake")
    with tempfile.TemporaryDirectory() as tmp:
        res = audit.audit(["fakecat"], "quick", out_dir=tmp, built=[(cat, src, task)], recipes={key: family},
                          quiet=True)
        on_disk = json.loads((Path(tmp) / "audit.json").read_text(encoding="utf-8"))
    assert on_disk["summary"] == res["summary"]
    return res["sources"][0], res


def numeric_samples(n=3):
    return [Sample(id=f"q{i}", input=f"What is {i}+40?", target=str(40 + i)) for i in range(n)]


def mc_samples(n=3, bad_key=False):
    out = []
    for i in range(n):
        out.append(Sample(id=f"m{i}", input=f"Pick {i}", choices=["w", "x", "y", "z"],
                          target="K" if bad_key and i == 0 else "ABCD"[i % 4]))
    return out


class AuditRules(unittest.TestCase):
    def test_correct_scorer_passes_all_three_rules(self):
        row, res = run_audit(fresh.final_answer(), numeric_samples())
        self.assertEqual(row["status"], "ok")
        self.assertEqual((row["reference"], row["empty"], row["wrong"]),
                         ({"n": 3, "pass": 3}, {"n": 3, "fail": 3}, {"n": 3, "fail": 3}))
        self.assertFalse(row["violations"] or row["errors"] or row["no_reference"])
        self.assertEqual(res["summary"]["defects"], 0)

    def test_scorer_that_always_says_correct_is_a_defect_on_empty_and_wrong(self):
        row, res = run_audit(always_correct(), numeric_samples())
        self.assertEqual(row["status"], "defect")
        self.assertEqual(row["reference"]["pass"], 3)
        self.assertEqual({v["variant"] for v in row["violations"]}, {"empty", "wrong"})
        self.assertEqual(len(row["violations"]), 6)
        v = next(v for v in row["violations"] if v["variant"] == "wrong")
        self.assertEqual(v["reply"], "ANSWER: " + audit.wrong_text(v["target"]))     # the reply that was sent
        self.assertEqual(v["target"], str(40 + int(v["sample"][1:])))
        self.assertEqual(res["summary"]["defects"], 1)

    def test_scorer_that_never_matches_is_a_defect_on_the_reference(self):
        row, _ = run_audit(never_matches(), numeric_samples())
        self.assertEqual(row["status"], "defect")
        self.assertEqual(row["reference"]["pass"], 0)
        self.assertEqual({v["variant"] for v in row["violations"]}, {"reference"})
        self.assertEqual((row["empty"]["fail"], row["wrong"]["fail"]), (3, 3))
        self.assertIn("reference", row["violations"][0]["rule"])

    def test_scorer_that_passes_an_empty_reply_is_a_defect_on_empty_only(self):
        row, _ = run_audit(accepts_empty(), numeric_samples())
        self.assertEqual(row["status"], "defect")
        self.assertEqual({v["variant"] for v in row["violations"]}, {"empty"})
        self.assertEqual((row["reference"]["pass"], row["wrong"]["fail"]), (3, 3))

    def test_multiple_choice_marks_the_choice_like_multiple_choice_does(self):
        row, _ = run_audit(choice(), mc_samples(4), key="fakemc", family="mc")
        self.assertEqual(row["status"], "ok", row)
        self.assertEqual((row["reference"]["pass"], row["empty"]["fail"], row["wrong"]["fail"]), (4, 4, 4))

    def test_a_key_beyond_the_choices_is_reported_not_swallowed(self):
        row, res = run_audit(choice(), mc_samples(2, bad_key=True), key="fakemc", family="mc")
        self.assertEqual(row["status"], "defect")          # choice() raises on the key, so the item cannot be graded
        self.assertTrue(any("beyond" in e["error"] or "Unexpected" in e["error"] for e in row["errors"]), row["errors"])

    def test_source_without_a_reference_is_flagged_and_still_checked_for_empty(self):
        row, res = run_audit(never_matches(), numeric_samples(), key="noref", family="ifeval")
        self.assertTrue(row["no_reference"])
        self.assertEqual((row["reference"]["n"], row["empty"]["fail"], row["wrong"]["n"]), (0, 3, 0))
        self.assertEqual(row["status"], "ok")
        self.assertEqual(res["summary"]["no_reference"], 1)

    def test_unknown_scorer_is_skipped_with_a_reason_never_guessed(self):
        row, res = run_audit(never_matches(), numeric_samples(), key="mystery", family=None)
        self.assertEqual(row["status"], "skipped")
        self.assertIn("no audit recipe", row["skipped"])
        self.assertEqual(res["summary"]["skipped"], 1)
        self.assertEqual(res["summary"]["defects"], 0)

    def test_sandbox_source_is_skipped_with_a_reason_when_docker_is_down(self):
        task = Task(dataset=MemoryDataset(numeric_samples(), name="sbx"), scorer=never_matches(), sandbox="docker",
                    name="sbx")
        src = catalog.Source("sbx", "Sandboxed", build=None, sandbox=True)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(audit, "_docker_up", return_value=False):
            res = audit.audit(["c"], "quick", out_dir=tmp, built=[(catalog.Category("c", "C", "c"), src, task)],
                              recipes={"sbx": "answer_line"}, quiet=True)
        row = res["sources"][0]
        self.assertEqual(row["status"], "skipped")
        self.assertIn("Docker is not running", row["skipped"])
        self.assertEqual((row["reference"]["n"], row["violations"], row["errors"]), (0, [], []))
        self.assertIn("SKIPPED", audit.format_table(res))

    def test_table_has_one_line_per_source_and_the_totals_line(self):
        _, res = run_audit(always_correct(), numeric_samples())
        lines = audit.format_table(res).splitlines()
        self.assertTrue(lines[0].split()[1] == "fake" and "DEFECT" in lines[0])
        self.assertEqual(lines[-1], "audit: 1 sources, 1 with defects, 0 without a reference")


class Recipes(unittest.TestCase):
    def test_wrong_text_changes_the_answer(self):
        w = audit.wrong_text
        self.assertEqual(w("41"), "42")
        self.assertEqual(w("-1"), "0")
        self.assertEqual(w("2030-05-04"), "2031-05-04")
        self.assertEqual(w("13:45"), "14:45")
        self.assertEqual(w("Yes"), "No")
        self.assertEqual(w("False"), "True")
        self.assertEqual(w("valid"), "invalid")
        self.assertEqual(w("Friday"), "qqq-incorrect")
        self.assertFalse(w("Friday").lower().endswith("answer"))   # a punctuation-stripped 'ANSWER: >' key is just 'answer'
        self.assertNotEqual(w("2.5E-5"), "2.5E-5")

    def test_wrong_answer_avoids_every_accepted_target(self):
        s = Sample(id=1, input="q", target=["6", "7"])               # DROP keys list several accepted answers
        self.assertNotIn(audit._wrong_answer(s), ["6", "7"])

    def test_chembench_numeric_wrong_is_outside_the_one_percent_tolerance(self):
        s = Sample(id=1, input="q", target="-869", metadata={"task_type": "mae"})
        text = audit.FAMILIES["chembench"]("wrong", s, None).text
        self.assertGreater(abs(float(text[len("[ANSWER]"):-len("[/ANSWER]")]) + 869) / 869, 0.01)

    def test_dyck_reply_is_the_bracket_payload_and_wrong_swaps_the_brackets(self):
        s = Sample(id=1, input="q", target="ANSWER: ) }", metadata={"dataset_type": types.SimpleNamespace(name="DYCK")})
        self.assertEqual(audit.FAMILIES["bbh"]("reference", s, None).text, "ANSWER: ) }")
        self.assertEqual(audit.FAMILIES["bbh"]("wrong", s, None).text, "ANSWER: ] >")

    def test_apps_reference_wrapper_returns_stdout_for_text_and_lines_for_a_list(self):
        ns = {}
        exec(audit._apps_wrapper("n = int(input())\nprint(n * 2)"), ns)
        self.assertEqual((ns["solution"]("4\n"), ns["solution"](["4"])), ("8\n", ["8"]))
        old = {}                                   # a Python-2-era solution: fractions.gcd and sys.stdin.buffer
        exec(audit._apps_wrapper("import sys\nfrom fractions import gcd\nprint(gcd(12, int(sys.stdin.buffer.readline())))"), old)
        self.assertEqual(old["solution"]("18\n"), "6\n")

    def test_every_catalog_scorer_family_has_a_recipe(self):
        for fam in list(audit.SOURCE_FAMILY.values()) + list(audit.SCORER_FAMILY.values()):
            self.assertIn(fam, audit.FAMILIES)

    def test_mc_reply_follows_shuffled_choices(self):
        s = Sample(id=1, input="q", choices=["a", "b", "c"], target="A")
        ref = audit.FAMILIES["mc"]("reference", s, [2, 0, 1])      # the right choice (original 0) is shown second
        wrong = audit.FAMILIES["mc"]("wrong", s, [2, 0, 1])
        self.assertEqual((ref.text, wrong.text), ("ANSWER: B", "ANSWER: A"))


class Cli(unittest.TestCase):
    def cli(self, *args):
        p = subprocess.run([sys.executable, "-m", "evalkit.run", *args], cwd=LAB, capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONIOENCODING="utf-8"), timeout=180)
        return p.returncode, p.stdout, p.stderr

    def test_audit_flag_is_in_help_with_its_exit_codes(self):
        code, out, _ = self.cli("--help")
        self.assertEqual(code, 0)
        self.assertIn("--audit", out)
        self.assertIn("exit 1", out.replace("\n", " ").replace("  ", " "))

    def test_audit_rejects_an_unknown_category_before_any_work(self):
        code, out, err = self.cli("--audit", "--categories", "nope")
        self.assertEqual(code, 2)
        self.assertIn("UNKNOWN_CHOICE", err)

    def test_audit_needs_no_models_and_no_terminal(self):
        code, out, err = self.cli("--audit", "--length", "bogus")
        self.assertEqual(code, 2)                           # refused for the length, not for a missing --models / terminal
        self.assertNotIn("NEEDS_TTY", err)


if __name__ == "__main__":
    unittest.main()
