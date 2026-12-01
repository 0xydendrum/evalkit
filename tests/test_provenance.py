"""evalkit provenance tests: GGUF hash cache, llama-server --version parsing, nvidia-smi parsing, /props.

No GPU, no model, no llama-server: the server is a fake /props on a local http.server thread, and --version is a
shell script in a temp folder. Run from the lab folder: .venv/bin/python -m unittest discover -s tests -p "test_provenance.py" -v
"""
import hashlib
import http.server
import json
import os
import socket
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

from evalkit import provenance as P  # noqa: E402


class Sha256Cache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cache = self.dir / "cache" / "sha256.json"   # the cache folder does not exist yet

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, data=b"x" * (3 << 20) + b"tail"):
        f = self.dir / "model.gguf"
        f.write_bytes(data)
        return f

    def test_matches_hashlib_and_creates_cache_dir(self):
        f = self.make()
        self.assertEqual(P.gguf_sha256(f, cache=self.cache), hashlib.sha256(f.read_bytes()).hexdigest())
        self.assertTrue(self.cache.is_file())

    def test_second_call_is_served_from_cache(self):
        f = self.make()
        P.gguf_sha256(f, cache=self.cache)
        with mock.patch("hashlib.sha256", wraps=hashlib.sha256) as h:
            again = P.gguf_sha256(f, cache=self.cache)
        self.assertEqual(h.call_count, 0)
        self.assertEqual(again, hashlib.sha256(f.read_bytes()).hexdigest())

    def test_changed_file_is_rehashed(self):
        f = self.make(b"a" * 100)
        first = P.gguf_sha256(f, cache=self.cache)
        # same size, new content, new mtime: only the mtime_ns check can notice this
        f.write_bytes(b"b" * 100)
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        second = P.gguf_sha256(f, cache=self.cache)
        self.assertNotEqual(first, second)
        self.assertEqual(second, hashlib.sha256(b"b" * 100).hexdigest())

    def test_missing_file_is_none(self):
        self.assertIsNone(P.gguf_sha256(self.dir / "nope.gguf", cache=self.cache))
        self.assertFalse(P.needs_hash(self.dir / "nope.gguf", cache=self.cache))

    def test_corrupt_cache_is_ignored(self):
        f = self.make(b"abc")
        self.cache.parent.mkdir(parents=True)
        self.cache.write_text("{not json", encoding="utf-8")
        self.assertEqual(P.gguf_sha256(f, cache=self.cache), hashlib.sha256(b"abc").hexdigest())

    def test_needs_hash_tracks_the_cache(self):
        f = self.make(b"hello")
        self.assertTrue(P.needs_hash(f, cache=self.cache))
        P.gguf_sha256(f, cache=self.cache)
        self.assertFalse(P.needs_hash(f, cache=self.cache))


class ServerBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_parses_version_line(self):
        exe = self.dir / "fake-llama-server"
        exe.write_text('#!/bin/sh\necho "version: 9.9.9 (build 42, commit abc1234)"\n', encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        got = P.server_build(str(exe))
        self.assertEqual((got["version"], got["build"], got["commit"]), ("9.9.9", 42, "abc1234"))
        self.assertIn("version: 9.9.9 (build 42, commit abc1234)", got["raw"])
        self.assertNotIn("error", got)

    def test_missing_binary_is_error_dict(self):
        got = P.server_build(str(self.dir / "no-such-server"))
        self.assertIn("error", got)


class ServerProps(unittest.TestCase):
    TEMPLATE = "{% for m in messages %}{{ m.content }}{% endfor %}"

    @classmethod
    def setUpClass(cls):
        body = json.dumps({
            "build_info": "b42-abc1234",
            "model_path": "/models/fake.gguf",
            "chat_template": cls.TEMPLATE,
            "default_generation_settings": {"n_ctx": 4096, "id": 0},
        }).encode("utf-8")

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/props":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        cls.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_reads_props_fields(self):
        got = P.server_props(self.port)
        self.assertEqual(got["build_info"], "b42-abc1234")
        self.assertEqual(got["model_path"], "/models/fake.gguf")
        self.assertEqual(got["n_ctx"], 4096)
        self.assertEqual(got["chat_template_sha256"], hashlib.sha256(self.TEMPLATE.encode()).hexdigest())

    def test_closed_port_is_error_dict(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()   # nothing listens here any more
        self.assertIn("error", P.server_props(port))


class Gpus(unittest.TestCase):
    def test_no_nvidia_smi_gives_empty_list(self):
        with mock.patch("shutil.which", return_value=None):
            self.assertEqual(P.gpus(), [])

    def test_parses_csv_with_comma_in_name(self):
        fake = mock.Mock(returncode=0, stdout="0, NVIDIA GeForce RTX 3060, 550.54.14, 12288\n")
        with mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch("subprocess.run", return_value=fake):
            self.assertEqual(P.gpus(), [{"index": 0, "name": "NVIDIA GeForce RTX 3060", "driver": "550.54.14",
                                         "memory_mib": 12288}])


if __name__ == "__main__":
    unittest.main()
