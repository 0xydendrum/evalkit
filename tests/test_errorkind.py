"""2.4.0: errored rows say whose failure it was (server / sandbox / grader / other)."""
import unittest
from types import SimpleNamespace as NS

from evalkit import report
from evalkit import run as R


def sample(error=None, value="C"):
    return NS(epoch=1, id=1, metadata={"evalkit_category": "x", "evalkit_source": "s"}, model_usage={}, error=error,
              messages=[], total_time=1.0, choices=None, input="q", target="t", output=NS(completion="a", choices=[]),
              scores={"s": NS(value=value, answer="a", explanation="")} if value is not None else {})


class ErrorKind(unittest.TestCase):
    def kind(self, s):
        (row,) = R.rows_from_logs([NS(samples=[s])], "m")
        return row["correct"], row["error_kind"]

    def test_kinds(self):
        self.assertEqual(self.kind(sample()), (True, None))
        self.assertEqual(self.kind(sample(value="I")), (False, None))
        self.assertEqual(self.kind(sample(value=None)), (None, "grader"))          # no readable score, no error
        self.assertEqual(self.kind(sample(NS(message="APIConnectionError: Connection error.", traceback=""))),
                         (None, "server"))
        self.assertEqual(self.kind(sample(NS(message="Request timed out (timeout)", traceback=""))), (None, "server"))
        self.assertEqual(self.kind(sample(NS(message="RuntimeError: docker compose up failed", traceback=""))),
                         (None, "sandbox"))
        self.assertEqual(self.kind(sample(NS(message="ValueError: could not convert string to float: 'C/I'",
                                              traceback='File ".../inspect_ai/scorer/_model.py", line 3'))),
                         (None, "grader"))
        self.assertEqual(self.kind(sample(NS(message="KeyError: 'x'", traceback=""))), (None, "other"))

    def test_report_counts_kinds_and_old_runs(self):
        run = {"models": [{"key": "m", "label": "M", "wall_s": 1}], "categories": [{"key": "x", "label": "x"}],
               "sources": {"s": ""}, "palette": {}}
        rows = [{"model": "m", "category": "x", "source": "s", "sample_id": "1", "correct": True},
                {"model": "m", "category": "x", "source": "s", "sample_id": "2", "correct": None, "error_kind": "grader"},
                {"model": "m", "category": "x", "source": "s", "sample_id": "3", "correct": None, "error_kind": "server"},
                {"model": "m", "category": "x", "source": "s", "sample_id": "4", "correct": None}]   # pre-2.4 row
        out = report.summarize(run, rows)
        self.assertEqual(out["model_err_kinds"]["m"], {"grader": 1, "server": 1, "unrecorded": 1})
        self.assertEqual(out["model_overall"]["m"]["n"], 1)          # errors stay out of the denominator
        self.assertIn("grader 1, server 1, unrecorded 1", report.generate_errors_table(out, ["m"], run["categories"]))


if __name__ == "__main__":
    unittest.main()
