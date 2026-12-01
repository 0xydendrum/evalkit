"""2.4.0: --remote (models served elsewhere, e.g. a rented pod through lium port-forward)."""
import subprocess
import sys
import unittest
from pathlib import Path

from evalkit import run as R

LAB = Path(__file__).resolve().parents[1]


class Remote(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(R.parse_remote(None), {})
        self.assertEqual(R.parse_remote("qwen35-4b=http://127.0.0.1:18201/v1/, inkling2-mini=http://127.0.0.1:18202"),
                         {"qwen35-4b": "http://127.0.0.1:18201", "inkling2-mini": "http://127.0.0.1:18202"})

    def test_bad_entries_exit_2(self):
        for spec in ("nope=http://x:1", "qwen35-4b=127.0.0.1:18201", "qwen35-4b"):
            p = subprocess.run([sys.executable, "-m", "evalkit.run", "--models", "qwen35-4b", "--categories", "math",
                                "--length", "1", "--remote", spec, "--yes", "--json"], cwd=LAB, capture_output=True,
                               text=True, timeout=120, stdin=subprocess.DEVNULL)
            self.assertEqual(p.returncode, 2, spec + p.stderr[-500:])
            self.assertIn("BAD_REMOTE", p.stderr)

    def test_unreachable_remote_is_a_model_error_not_a_crash(self):
        self.assertFalse(R.remote_healthy("http://127.0.0.1:1", wait_s=1))


if __name__ == "__main__":
    unittest.main()
