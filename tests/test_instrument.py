"""2.4.0 loop 11: the report's Instrument checks section."""
import unittest

from evalkit import report

PROV = {"gguf_sha256": "b252c5610a42ca82d20fe2a12813e9d0", "server": {"version": "1.1.0-dev", "commit": "5a09582"},
        "gpus": [{"name": "Tesla P40"}]}


class InstrumentSection(unittest.TestCase):
    def test_old_runs_have_no_section(self):
        self.assertEqual(report.generate_instrument_section([{"key": "a", "label": "A"}]), "")

    def test_ok_and_warning_rows(self):
        html = report.generate_instrument_section([
            {"key": "a", "label": "A", "provenance": PROV, "lp_probe": {"ok": True, "n": 8, "conf_spread": 0.0},
             "server_args": ["-m", "x.gguf", "--device", "CUDA1", "--fit", "off"]},
            {"key": "b", "label": "B<x>", "provenance": {"server": {"error": "FileNotFoundError"}},
             "lp_probe": {"ok": False, "why": ["3 generated token(s) came back without a logprob record"]}}])
        self.assertIn("Instrument checks", html)
        self.assertIn("ok: 8 identical requests agree, confidence spread 0.000", html)
        self.assertIn("b252c5610a42</code>", html)
        self.assertIn("1.1.0-dev (5a09582)", html)
        self.assertIn("Tesla P40 (used: CUDA1)", html)
        self.assertIn("WARNING: 3 generated token(s)", html)
        self.assertIn("B&lt;x&gt;", html)
        self.assertIn("FileNotFoundError", html)


if __name__ == "__main__":
    unittest.main()
