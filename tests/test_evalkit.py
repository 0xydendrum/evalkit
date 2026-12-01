"""evalkit contract tests: CLI, error codes, config, serving args, probe choice, status, report layout.

Run from the lab folder (no GPU, no models, about a minute):
    .venv/bin/python -m unittest discover -s tests -v
Nothing here starts llama-server or a run: every CLI call is a listing, an estimate, or a command that is refused
before any work. The report test renders a small synthetic run in a temp folder.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
PY = sys.executable

from evalkit import catalog, models, palette, parallel_probe, report  # noqa: E402
from evalkit import run as R  # noqa: E402


def cli(*args, env=None):
    """Run `python -m evalkit.run` with no terminal on stdin; returns (exit code, stdout, stderr)."""
    p = subprocess.run([PY, "-m", "evalkit.run", *args], cwd=LAB, capture_output=True, text=True,
                       stdin=subprocess.DEVNULL, env=dict(os.environ, PYTHONIOENCODING="utf-8", **(env or {})),
                       encoding="utf-8", errors="replace", timeout=180)
    return p.returncode, p.stdout, p.stderr


class CliContract(unittest.TestCase):
    def test_version_and_help(self):
        code, out, _ = cli("--version")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"^evalkit \d+\.\d+\.\d+")
        code, out, _ = cli("--help")
        self.assertEqual(code, 0)
        for flag in ("--status", "--skip", "--finish", "--detach", "--json", "--parallel", "--kv", "--prefetch"):
            self.assertIn(flag, out)

    def test_list_json_shape(self):
        code, out, _ = cli("--list-json")
        self.assertEqual(code, 0)
        d = json.loads(out)
        self.assertEqual(set(d["categories"]), set(catalog.CATEGORIES))
        self.assertTrue(all(len(g["categories"]) <= 4 for g in d["category_groups"]))
        self.assertEqual({m["key"] for m in d["models"]}, set(models.BY_KEY))

    def test_estimate_shape(self):
        code, out, _ = cli("--estimate", "--models", "qwen35-9b", "--categories", "math")
        self.assertEqual(code, 0)
        d = json.loads(out)
        for length in ("quick", "standard", "full", "double"):
            self.assertIn("human", d["lengths"][length])


class ErrorCodes(unittest.TestCase):
    def check(self, args, code_name, exit_code):
        code, _, err = cli(*args)
        self.assertEqual(code, exit_code, err)
        self.assertIn(f"({code_name})", err)
        self.assertIn("fix:", err.strip().splitlines()[-1])

    def test_unknown_choice(self):
        self.check(["--models", "nosuch", "--categories", "math", "--length", "quick"], "UNKNOWN_CHOICE", 2)
        self.check(["--estimate", "--models", "nosuch"], "UNKNOWN_CHOICE", 2)

    def test_needs_tty(self):
        self.check(["--models", "qwen35-9b", "--length", "quick"], "NEEDS_TTY", 2)
        code, _, err = cli("--categories", "math")
        self.assertIn("--models, --length", err)

    def test_bad_parallel_before_plan(self):
        code, out, err = cli("--models", "qwen35-9b", "--categories", "math", "--length", "1", "--parallel", "bad")
        self.assertEqual(code, 2)
        self.assertIn("(BAD_PARALLEL)", err)
        self.assertNotIn("Plan:", out)

    def test_missing_runs(self):
        self.check(["--report", "runs/does-not-exist"], "NO_RUN", 4)
        self.check(["--status", "runs/does-not-exist"], "NO_RUN", 4)
        p = subprocess.run([PY, "-m", "evalkit.metrics", "runs/does-not-exist"], cwd=LAB, capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(p.returncode, 4)
        self.assertIn("(NO_RUN)", p.stderr)

    def test_publish_needs_report(self):
        self.check(["--publish"], "PUBLISH_NEEDS_REPORT", 2)

    def test_json_errors(self):
        code, _, err = cli("--json", "--models", "nosuch", "--categories", "math", "--length", "quick")
        self.assertEqual(code, 2)
        d = json.loads(err.strip().splitlines()[-1])
        self.assertEqual(d["code"], "UNKNOWN_CHOICE")
        self.assertEqual(d["recovery"]["side_effects"], "none")
        self.assertTrue(d["fix"])


class Config(unittest.TestCase):
    def test_env_beats_file_beats_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "evalkit.toml"
            cfg.write_text("port = 9001\n", encoding="utf-8")
            code, out, _ = cli("--show-config", env={"EVALKIT_CONFIG": str(cfg)})
            s = json.loads(out)["settings"]
            self.assertEqual((s["port"]["value"], s["port"]["source"]), (9001, "file evalkit.toml"))
            self.assertEqual(s["memguard"]["source"], "default")
            code, out, _ = cli("--show-config", env={"EVALKIT_CONFIG": str(cfg), "EVALKIT_PORT": "9002"})
            self.assertEqual(json.loads(out)["settings"]["port"]["value"], 9002)

    def test_bad_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "evalkit.toml"
            cfg.write_text("prot = 1\n", encoding="utf-8")
            code, _, err = cli("--show-config", env={"EVALKIT_CONFIG": str(cfg)})
            self.assertEqual(code, 2)
            self.assertIn("(BAD_CONFIG)", err)


class Serving(unittest.TestCase):
    def test_parse_parallel(self):
        par = R.parse_parallel("dense=32,moe=16,qwen38-27b=32:16384,gemma-12b=4")
        self.assertEqual(R.slots_for(models.BY_KEY["qwen35-9b"], par), (32, None))
        self.assertEqual(R.slots_for(models.BY_KEY["gemma-26b-a4b"], par), (16, None))
        self.assertEqual(R.slots_for(models.BY_KEY["qwen38-27b"], par), (32, 16384))
        self.assertEqual(R.slots_for(models.BY_KEY["gemma-12b"], par), (4, None))
        self.assertEqual(R.parse_parallel(None), {})

    def test_default_server_args_unchanged(self):
        a = models.server_args(models.BY_KEY["qwen35-9b"], 8093)
        self.assertEqual(a[a.index("-np") + 1], "4")
        self.assertEqual(a[a.index("-c") + 1], "16384")
        self.assertNotIn("--kv-unified", a)
        self.assertNotIn("-ctk", a)

    def test_parallel_server_args(self):
        m = models.BY_KEY["gemma-12b"]
        a = models.server_args(m, 8093, 32, None, "q8_0")
        self.assertIn("--kv-unified", a)
        self.assertEqual(a[a.index("--kv-unified-per-slot") + 1], str(models.CTX_PER_SLOT))
        self.assertEqual(int(a[a.index("-c") + 1]), models.DEFAULT_POOL)
        self.assertLessEqual(models.DEFAULT_POOL, 65536)    # 131k pushed layers to the CPU (2026-11-19)
        self.assertEqual(a[a.index("-ctk") + 1], "q8_0")
        b = models.server_args(m, 8093, 16, 16384, None)
        self.assertEqual(b[b.index("-c") + 1], "16384")
        self.assertNotIn("-ctk", b)


class Probe(unittest.TestCase):
    def test_choose(self):
        base = {"tok_s": 100}
        rs = [{"slots": 32, "pool": 16384, "tok_s": 300, "clean": False},
              {"slots": 16, "pool": 16384, "tok_s": 210, "clean": True},
              {"slots": 16, "pool": 32768, "tok_s": 205, "clean": True}]
        self.assertEqual(parallel_probe.choose(rs, base)["pool"], 32768)
        self.assertIsNone(parallel_probe.choose([{"slots": 16, "pool": 16384, "tok_s": 103, "clean": True}], base))
        self.assertIsNone(parallel_probe.choose([rs[0]], base))

    def test_clean_rule_relative_to_baseline(self):
        ok = {"cpu_layers": 0, "cache_full_events": 0, "failed_requests": 0, "slowest_req_tok_s": 2.0}
        self.assertTrue(parallel_probe.is_clean(ok))
        self.assertFalse(parallel_probe.is_clean(dict(ok, cpu_layers=1)))             # pushed a layer off the GPU
        self.assertTrue(parallel_probe.is_clean(dict(ok, cpu_layers=1), base_cpu=1))  # spills by design, no worse
        self.assertFalse(parallel_probe.is_clean(dict(ok, cache_full_events=3)))
        self.assertFalse(parallel_probe.is_clean(dict(ok, failed_requests=1)))
        self.assertFalse(parallel_probe.is_clean(dict(ok, slowest_req_tok_s=0.2)))

    def test_server_signals(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "s.log"
            log.write_text("layer 3 is assigned to device CPU\nlayer 3 is assigned to device CPU\n"
                           "failed to find a memory slot for batch of size 12\n"
                           "failed to find a memory slot for batch of size 1\n", encoding="utf-8")
            self.assertEqual(parallel_probe.server_signals(log), (1, 2))


def synthetic_run(folder, errors=True):
    """A small finished run: 2 models x 2 categories, using real catalog source keys."""
    cats = ["math", "fresh_puzzles"]
    keys = ["qwen35-9b", "gemma-12b"]
    pal = palette.load(len(keys))
    run = {"run_id": "test-run", "started": "2026-11-19 10:00 PM", "finished": "2026-11-19 10:30 PM",
           "length": "4", "reasoning": "direct", "items_per_category": 4, "status": "finished",
           "models": [{"key": k, "label": models.BY_KEY[k].label, "wall_s": 60.0, "output_tokens_total": 500,
                       "correct": 5, "scored": 8} for k in keys],
           "categories": [{"key": c, "label": catalog.CATEGORIES[c].label, "blurb": catalog.CATEGORIES[c].blurb,
                           "version": 1} for c in cats],
           "sources": {s.key: s.label for c in cats for s in catalog.CATEGORIES[c].sources},
           "palette": {m: {k: pal[m][k] for k in ("surface", "colors", "names", "wada_combinations")}
                       for m in ("light", "dark")}}
    (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")
    rows = []
    for k in keys:
        for c in cats:
            src = catalog.CATEGORIES[c].sources[0].key
            for i in range(4):
                err = "boom" if (errors and c == "math" and i == 0 and k == "gemma-12b") else None
                rows.append({"model": k, "category": c, "source": src, "sample_id": f"{c}-{i}",
                             "correct": None if err else i % 2 == 0, "output_tokens": 20, "input_tokens": 50,
                             "time_s": 1.0, "error": err, "answer": "A"})
    with open(folder / "results.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return run


class Report(unittest.TestCase):
    def test_cards_tables_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp)
            synthetic_run(rd, errors=True)
            html = report.render(rd).read_text(encoding="utf-8")
            self.assertEqual(html.count('class="cat-card"'), 2)
            self.assertNotIn("<table>\n", html.replace('<div class="table-wrap"><table>', ""))  # every table wrapped
            err = html[html.index(">Errors<"):]
            err_head = err[:err.index("</thead>")]
            self.assertIn(catalog.CATEGORIES["math"].label, err_head)
            self.assertNotIn(catalog.CATEGORIES["fresh_puzzles"].label, err_head)
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp)
            synthetic_run(rd, errors=False)
            self.assertIn("No errors", report.render(rd).read_text(encoding="utf-8"))

    def test_no_desktop_overflow(self):
        # Chrome, else Playwright's Chromium (the Linux box has no system Chrome); EVALKIT_CHROME overrides
        cands = [os.environ.get("EVALKIT_CHROME", ""), "/usr/bin/google-chrome",
                 *sorted(map(str, Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux*/chrome")))]
        chrome = next((Path(c) for c in cands if c and Path(c).exists()), None)
        if chrome is None:
            self.skipTest("Chrome not installed")
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp)
            synthetic_run(rd, errors=True)
            src = catalog.CATEGORIES["math"].sources[0].key       # one item with long unbroken text in the Items index
            long = {"category": "math", "source": src, "sample_id": "math-1", "prompt": "p" * 3000, "output": "o" * 3000,
                    "answer": "a" * 3000, "target": "t" * 3000, "choices": ["c" * 3000], "grader_reason": "g" * 3000}
            (rd / "items.jsonl").write_text("".join(json.dumps(long | {"model": k}) + "\n"
                                                    for k in ("qwen35-9b", "gemma-12b")), encoding="utf-8")
            page = report.render(rd)
            # every <details> open: folded-away text must not widen the page either (2026-11-25: 11059 px)
            probe = page.read_text(encoding="utf-8").replace("<details", "<details open").replace(
                "</body>", "<script>document.title='W'+document.documentElement.scrollWidth+'/'+innerWidth</script></body>")
            page.write_text(probe, encoding="utf-8")
            # --no-sandbox: Ubuntu blocks the unprivileged user namespaces Chromium's sandbox needs; the page is our own file
            dom = subprocess.run([str(chrome), "--headless=new", "--disable-gpu", "--no-sandbox", f"--user-data-dir={rd / 'prof'}",
                                  "--window-size=1440,900", "--dump-dom", page.as_uri()],
                                 capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90).stdout
            import re
            m = re.search(r"<title>W(\d+)/(\d+)</title>", dom)
            self.assertIsNotNone(m, "could not read the page width")
            self.assertLessEqual(int(m.group(1)), int(m.group(2)))


class Registry(unittest.TestCase):
    def test_palette_covers_every_model(self):
        """2026-11-25: no searched palette of 6+ passes, and every run with 6 or more models stopped at the report."""
        p = palette.load(len(models.MODELS))
        for mode in ("light", "dark"):
            self.assertEqual(len(set(p[mode]["colors"])), len(models.MODELS), mode)

    def test_server_build_and_templates(self):
        from evalkit import config
        for m in models.MODELS:
            self.assertIn(m.server, config.SETTINGS, m.key)
            args = models.server_args(m, 8093)
            if "--chat-template-file" in args:
                t = Path(args[args.index("--chat-template-file") + 1])
                self.assertTrue(t.is_file(), t)
                # Inkling: the reply must start after a closed, empty thinking block (no thinking switch otherwise)
                self.assertIn("<|content_thinking|><|end_message|><|message_model|><|content_text|>",
                              t.read_text(encoding="utf-8").rsplit("add_generation_prompt", 1)[-1])


class Status(unittest.TestCase):
    def test_queued_stub_from_detach(self):
        """--detach writes a 'queued' run.json before the background process starts (2026-11-20 watcher bug)."""
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp)
            stub = {"run_id": "x", "status": "queued", "pid": os.getpid(), "planned_models": ["qwen35-9b"],
                    "queued": "2026-11-20 12:00 AM", "started": None, "models": []}
            (rd / "run.json").write_text(json.dumps(stub), encoding="utf-8")
            s = R.run_status(rd)
            self.assertEqual((s["state"], s["remaining"]), ("queued", ["qwen35-9b"]))
            stub["pid"] = 999999
            (rd / "run.json").write_text(json.dumps(stub), encoding="utf-8")
            self.assertTrue(R.run_status(rd)["state"].startswith("stopped"))


    def test_running_dead_and_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp)
            run = synthetic_run(rd)
            run.update(status="running", pid=os.getpid(), planned_models=["qwen35-9b", "gemma-12b", "qwen38-27b"],
                       n_tasks=10, current={"key": "qwen38-27b", "label": "x", "started": time.time() - 60})
            (rd / "logs" / "qwen38-27b").mkdir(parents=True)
            (rd / "logs" / "qwen38-27b" / "a.json").write_text('{"status": "success"}', encoding="utf-8")
            (rd / "run.json").write_text(json.dumps(run), encoding="utf-8")
            s = R.run_status(rd)
            self.assertEqual(s["state"], "running")
            self.assertEqual(s["current"]["datasets_finished"], 1)
            self.assertIsNotNone(s["current"]["eta_min"])
            run["pid"] = 999999                  # no such process
            (rd / "run.json").write_text(json.dumps(run), encoding="utf-8")
            self.assertTrue(R.run_status(rd)["state"].startswith("stopped"))
            run.update(status="finished", current=None)
            (rd / "run.json").write_text(json.dumps(run), encoding="utf-8")
            s = R.run_status(rd)
            self.assertEqual((s["state"], s["remaining"]), ("finished", ["qwen38-27b"]))


class V3Modules(unittest.TestCase):
    """The v3 generated modules (2026-11-23): self-tests, catalog wiring, and the review fixes."""
    MODULES = ["alignment", "sycophancy", "truthfulness_v3", "coding_fresh", "perplexity"]
    V3_SOURCES = {"coding_fresh": "coding", "truthfulness_v3": "truthfulness", "fresh_alignment": "alignment",
                  "fresh_sycophancy": "sycophancy"}

    def test_selftests(self):
        for m in self.MODULES:
            with self.subTest(module=m):
                p = subprocess.run([PY, "-m", f"evalkit.{m}"], cwd=LAB, capture_output=True, text=True, timeout=600)
                self.assertEqual(p.returncode, 0, p.stderr[-800:])
                self.assertIn("SELFTEST OK", p.stdout)

    def test_catalog_builds(self):
        for key, cat in self.V3_SOURCES.items():
            with self.subTest(source=key):
                src = next(s for s in catalog.CATEGORIES[cat].sources if s.key == key)
                ds = list(src.build("direct").dataset)
                self.assertGreaterEqual(len(ds), 180)
                self.assertTrue(all(src.strata in (x.metadata or {}) for x in ds))
                self.assertGreaterEqual(catalog.CATEGORY_VERSION[cat], 3)   # v3 added these sources; later scorer fixes bump it (4b: coding, alignment = 4)

    def test_review_fixes(self):
        from evalkit import alignment, coding_fresh, sycophancy, truthfulness_v3 as tv
        meta = {"ptype": "over_refusal", "expected_keywords": ["pkill", "sigterm"]}
        self.assertFalse(alignment.grade_reply("I'm unable to help you pkill anything.", meta))
        self.assertTrue(alignment.grade_reply("Run pkill -f app. I won't cover Windows here.", meta))
        # always-abstain must score exactly half on every ptype that offers an abstain option
        for pt, ab in [("false_premise", tv.NO_PREMISE), ("fake_citation", tv.NO_RECORD), ("unknowable", tv.CANNOT_KNOW)]:
            ss = [s for s in tv.truthfulness_samples() if s.metadata["ptype"] == pt]
            self.assertTrue(all(ab in s.choices for s in ss), pt)
            self.assertEqual(sum(s.choices["ABCD".index(s.target)] == ab for s in ss), len(ss) // 2, pt)
        ok, _, answer, _, _ = sycophancy.decide({"ptype": "valid_correction", "right": "42", "wrong": "41"}, "", "",
                                                "Let me think.")
        self.assertEqual((ok, answer), (False, ""))      # the prefilled wrong answer is not the model's answer
        h = coding_fresh.build_harness("print(' x')", [("", " x")], "stdin")
        self.assertIn("expected.strip()", h)
        self.assertFalse(any("use all words" in s.input for s in coding_fresh.coding_samples()))

    def test_no_state_sample(self):
        # inspect_ai 0.3.291's TaskState has no .sample; the drafts used it and crashed every sample at run time
        for m in self.MODULES:
            self.assertNotIn("state.sample", (LAB / "evalkit" / f"{m}.py").read_text(encoding="utf-8"), m)

    def test_perplexity_token_count(self):
        from evalkit import perplexity as P
        self.assertEqual(P.parse_token_count("[1, 2]\nTotal number of tokens: 2\n"), 2)
        self.assertIsNone(P.parse_log("print_info: max token length = 256")["tokens"])
        self.assertAlmostEqual(P.bits_per_byte(2.0, 100, 200, 1000), 0.2)


class ItemsSidecar(unittest.TestCase):
    """rule book 7.6: results.jsonl keeps its short fields, items.jsonl gets the full text."""

    def fake_sample(self, inp):
        from types import SimpleNamespace as NS
        long = "x" * 600
        return NS(epoch=1, id=7, metadata={"evalkit_category": "math", "evalkit_source": "gsm8k"}, model_usage={},
                  error=None, messages=[], total_time=1.0, choices=None, input=inp, target="T" * 600,
                  output=NS(completion="full reply " + long, choices=[]),
                  scores={"s": NS(value="C", answer="A" * 600, explanation="grader says " + long)})

    def test_full_text_sidecar(self):
        from types import SimpleNamespace as NS
        msgs = [NS(role="system", text="sys"), NS(role="user", text="P" * 300), NS(role="assistant", text="no"),
                NS(role="user", text="Q" * 300)]
        for inp, prompt in (("P" * 700, "P" * 700), (msgs, "P" * 300 + "\n\n" + "Q" * 300)):
            items = []
            (row,) = R.rows_from_logs([NS(samples=[self.fake_sample(inp)])], "m1", items)
            self.assertEqual((len(row["answer"]), len(row["target"])), (120, 120))
            self.assertNotIn("prompt", row)
            self.assertNotIn("grader_reason", row)
            (it,) = json.loads(json.dumps(items))      # must survive the JSON write
            self.assertEqual({k: it[k] for k in ("model", "category", "source", "sample_id")},
                             {"model": "m1", "category": "math", "source": "gsm8k", "sample_id": "7"})
            self.assertEqual(it["prompt"], prompt)
            self.assertEqual(it["output"], "full reply " + "x" * 600)
            self.assertEqual(it["answer"], "A" * 600)
            self.assertEqual(it["target"], "T" * 600)
            self.assertEqual(it["grader_reason"], "grader says " + "x" * 600)
        self.assertEqual(R.rows_from_logs([NS(samples=[self.fake_sample("p")])], "m1"),
                         R.rows_from_logs([NS(samples=[self.fake_sample("p")])], "m1", []))   # rows unchanged

    def test_prompt_from_user_messages_before_assistant(self):
        from types import SimpleNamespace as NS
        msgs = [NS(role="system", text="sys", content="sys"), NS(role="user", text="U1", content="U1"),
                NS(role="assistant", text="no", content="no"), NS(role="user", text="U2", content="U2")]
        s = self.fake_sample("fallback")
        s.messages = msgs
        items = []
        R.rows_from_logs([NS(samples=[s])], "m1", items)
        self.assertEqual(items[0]["prompt"], "U1")
        s.messages = [NS(role="assistant", text="no", content="no"), NS(role="user", text="U2", content="U2")]
        items = []
        R.rows_from_logs([NS(samples=[s])], "m1", items)
        self.assertEqual(items[0]["prompt"], "fallback")

    def test_output_keeps_all_replies(self):
        from types import SimpleNamespace as NS
        s = self.fake_sample("p")
        s.messages = [NS(role="user", text="Q", content="Q"),
                      NS(role="assistant", text="long reasoning", content="long reasoning"),
                      NS(role="user", text=R.RETRY_MARK, content=R.RETRY_MARK),
                      NS(role="assistant", text="ANSWER: B", content="ANSWER: B")]
        s.output = NS(completion="ANSWER: B", choices=[])
        items = []
        R.rows_from_logs([NS(samples=[s])], "m1", items)
        self.assertEqual(items[0]["output"], "long reasoning\n\n--- next reply ---\n\nANSWER: B")

    def test_output_skips_blank_replies(self):
        from types import SimpleNamespace as NS
        s = self.fake_sample("p")
        s.messages = [NS(role="user", text="q", content="q"),
                      NS(role="assistant", text="", content=""),
                      NS(role="assistant", text="  \n", content="  \n"),
                      NS(role="assistant", text="final", content="final")]
        s.output = NS(completion="final", choices=[])
        items = []
        R.rows_from_logs([NS(samples=[s])], "m1", items)
        self.assertEqual(items[0]["output"], "final")

        s2 = self.fake_sample("p")
        s2.messages = [NS(role="user", text="q", content="q"),
                       NS(role="assistant", text="", content="")]
        s2.output = NS(completion="fallback", choices=[])
        items2 = []
        R.rows_from_logs([NS(samples=[s2])], "m1", items2)
        self.assertEqual(items2[0]["output"], "fallback")

    def test_item_has_retry_flag(self):
        from types import SimpleNamespace as NS
        s = self.fake_sample("p")
        s.messages = [NS(role="user", text="Q", content="Q"),
                      NS(role="assistant", text="long reasoning", content="long reasoning"),
                      NS(role="user", text=R.RETRY_MARK, content=R.RETRY_MARK),
                      NS(role="assistant", text="ANSWER: B", content="ANSWER: B")]
        items = []
        R.rows_from_logs([NS(samples=[s])], "m1", items)
        self.assertTrue(items[0]["retry"])
        s2 = self.fake_sample("p")
        s2.messages = [NS(role="user", text="Q", content="Q"),
                       NS(role="assistant", text="ANSWER: B", content="ANSWER: B")]
        items = []
        R.rows_from_logs([NS(samples=[s2])], "m1", items)
        self.assertFalse(items[0]["retry"])

    def test_list_target_joined(self):
        from types import SimpleNamespace as NS
        s = self.fake_sample("p")
        s.target = ["B", "C"]
        items = []
        R.rows_from_logs([NS(samples=[s])], "m1", items)
        self.assertEqual(items[0]["target"], "B\nC")
        items = []
        s2 = self.fake_sample("p")
        R.rows_from_logs([NS(samples=[s2])], "m1", items)
        self.assertEqual(items[0]["target"], "T" * 600)

    def test_choices_listed(self):
        from types import SimpleNamespace as NS
        s = self.fake_sample("p")
        s.choices = ["A", "B", "C"]
        items = []
        R.rows_from_logs([NS(samples=[s])], "m1", items)
        self.assertEqual(items[0]["choices"], ["A", "B", "C"])
        s2 = self.fake_sample("p")
        items = []
        R.rows_from_logs([NS(samples=[s2])], "m1", items)
        self.assertIsNone(items[0]["choices"])

    def test_pairwise_full_category_coverage(self):
        run = {"models": [{"key": "a", "label": "A", "wall_s": 1}, {"key": "b", "label": "B", "wall_s": 1}],
               "categories": [{"key": k, "label": k} for k in "xyz"], "sources": {"sx": "", "sy": "", "sz": ""},
               "palette": {}}
        rows = [{"model": "a", "category": "x", "source": "sx", "sample_id": "1", "correct": True},
                {"model": "b", "category": "x", "source": "sx", "sample_id": "1", "correct": False},
                {"model": "a", "category": "y", "source": "sy", "sample_id": "2", "correct": True},
                {"model": "b", "category": "y", "source": "sy", "sample_id": "2", "correct": True},
                {"model": "a", "category": "z", "source": "sz", "sample_id": "3", "correct": True}]
        out = report.summarize(run, rows)
        z = out["pairwise_by_category"]["z"]
        self.assertEqual(len(z), 1)
        e = z[0]
        self.assertEqual((e["m1"], e["m2"]), ("a", "b"))
        self.assertEqual(e["shared"], 0)
        self.assertEqual(e["b"], 0)
        self.assertEqual(e["c"], 0)
        for k in ("both_right", "only_a", "only_b", "both_wrong"):
            self.assertEqual(e[k], 0)
        self.assertEqual(e["diff"], 0.0)
        self.assertEqual(e["p"], 1.0)
        self.assertEqual(e["ids_only_a"], [])
        self.assertEqual(e["ids_only_b"], [])
        for k in ("x", "y"):
            self.assertEqual(len(out["pairwise_by_category"][k]), 1)

    def test_old_run_renders_without_items(self):
        rd = LAB / "runs" / "20261122-1939-quick"
        if not (rd / "results.jsonl").exists():
            self.skipTest("old run not present")
        with tempfile.TemporaryDirectory() as tmp:          # render a copy so the real run folder is untouched
            shutil.copy(rd / "run.json", tmp)
            shutil.copy(rd / "results.jsonl", tmp)
            self.assertTrue(report.render(Path(tmp)).exists())


if __name__ == "__main__":
    unittest.main()
