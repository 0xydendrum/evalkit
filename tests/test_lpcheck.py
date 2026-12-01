"""Logprob integrity probe against a fake OpenAI server (no GPU)."""
import http.server
import json
import threading
import unittest

from evalkit import lpcheck


def reply(letter="C", top=None, n_lp=None, completion_tokens=4):
    top = top or {"C": -0.01, "A": -5.0, "B": -6.0}
    toks = [("ANS", -0.0, {}), ("WER", -0.0, {}), (":", -0.0, {}), (" " + letter, top.get(letter, -0.01), top)]
    content = [{"token": t, "logprob": lp, "top_logprobs": [{"token": " " + k, "logprob": v} for k, v in tp.items()]}
               for t, lp, tp in toks][: n_lp if n_lp is not None else 4]
    return {"choices": [{"message": {"content": f"ANSWER: {letter}"}, "logprobs": {"content": content}}],
            "usage": {"completion_tokens": completion_tokens}}


class Fake:
    def __init__(self, replies):
        self.replies, self.i, self.lock = replies, 0, threading.Lock()
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                with outer.lock:
                    r = outer.replies[outer.i % len(outer.replies)]
                    outer.i += 1
                body = json.dumps(r).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


class LogprobProbe(unittest.TestCase):
    def run_probe(self, replies, **kw):
        f = Fake(replies)
        try:
            return lpcheck.probe(f.port, **kw)
        finally:
            f.close()

    def test_consistent_server_passes(self):
        r = self.run_probe([reply()])
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["answers"], ["C"] * 8)
        self.assertEqual(r["conf_spread"], 0.0)
        self.assertIn("agree", lpcheck.line(r))

    def test_spread_is_flagged(self):
        r = self.run_probe([reply(top={"C": -0.01, "A": -5.0}), reply(top={"C": -0.3, "A": -1.5})])
        self.assertFalse(r["ok"])
        self.assertGreater(r["conf_spread"], lpcheck.TOLERANCE)
        self.assertTrue(any("spread" in w for w in r["why"]), r["why"])

    def test_disagreeing_answers_are_flagged(self):
        r = self.run_probe([reply("C"), reply("A", top={"A": -0.01, "C": -5.0})])
        self.assertFalse(r["agree"])
        self.assertTrue(any("different answers" in w for w in r["why"]))

    def test_missing_records_are_flagged(self):
        r = self.run_probe([reply(n_lp=4, completion_tokens=6)])
        self.assertEqual(r["missing_records"], 16)
        self.assertFalse(r["ok"])

    def test_no_logprobs_at_all(self):
        r = self.run_probe([reply(n_lp=0, completion_tokens=0)])
        self.assertFalse(r["ok"])
        self.assertIsNone(r["conf_spread"])
        self.assertTrue(any("no letter probability" in w for w in r["why"]))

    def test_dead_server_reports_instead_of_raising(self):
        r = lpcheck.probe(1, n=2)          # port 1: connection refused
        self.assertFalse(r["ok"])
        self.assertIn("WARNING", lpcheck.line(r))


if __name__ == "__main__":
    unittest.main()
