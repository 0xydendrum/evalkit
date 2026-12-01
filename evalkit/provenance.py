"""Run provenance: what produced a model's numbers (GGUF hash, llama-server build, GPU, the server's /props).

Standard library only. Each probe returns an {"error": ...} dict (or None / []) instead of raising, so a missing
tool or a dead server never stops a run.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.request
from pathlib import Path

CACHE_DEFAULT = Path.home() / ".cache" / "evalkit" / "sha256.json"
CHUNK = 16 << 20
_VERSION = re.compile(r"version:\s*(\S+)\s+\(build (\d+), commit ([^)\s]+)\)")


def _cache_file(cache):
    return Path(cache) if cache else CACHE_DEFAULT


def _load(cache_file):
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _fresh(entry, st):
    """A cached hash counts only while the file's size and mtime (in ns) are unchanged."""
    return (isinstance(entry, dict) and "sha256" in entry
            and entry.get("size") == st.st_size and entry.get("mtime_ns") == st.st_mtime_ns)


def needs_hash(path, cache=None):
    """True when the file exists and its sha256 is not cached yet (run.py prints a note before hashing)."""
    p = os.path.abspath(str(path))
    if not os.path.isfile(p):
        return False
    return not _fresh(_load(_cache_file(cache)).get(p), os.stat(p))


def gguf_sha256(path, cache=None):
    """sha256 of the file as hex, cached by absolute path; None when the file is missing or unreadable."""
    p = os.path.abspath(str(path))
    if not os.path.isfile(p):
        return None
    st = os.stat(p)   # stat before hashing: a file that changes mid-read fails the freshness check next time
    cache_path = _cache_file(cache)
    store = _load(cache_path)
    if _fresh(store.get(p), st):
        return store[p]["sha256"]
    h = hashlib.sha256()
    try:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(CHUNK), b""):
                h.update(chunk)
    except OSError:
        return None
    digest = h.hexdigest()
    store[p] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.name + ".tmp")
        tmp.write_text(json.dumps(store, indent=1), encoding="utf-8")
        os.replace(tmp, cache_path)
    except OSError:
        pass   # a read-only cache directory only costs the cache, not the hash
    return digest


def server_build(binary):
    """Parse `llama-server --version`: {"version", "build", "commit", "raw"} or {"error"}."""
    try:
        r = subprocess.run([binary, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, errors="replace", timeout=20)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    out = r.stdout or ""
    raw = "\n".join(out.splitlines()[:2])
    m = _VERSION.search(out)
    if not m:
        return {"error": "no 'version:' line in --version output", "raw": raw}
    return {"version": m.group(1), "build": int(m.group(2)), "commit": m.group(3), "raw": raw}


def gpus():
    """nvidia-smi GPU list: [{"index", "name", "driver", "memory_mib"}], or [] when unavailable."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
                            "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                           text=True, timeout=20)
        if r.returncode != 0:
            return []
        out = []
        for line in r.stdout.splitlines():
            if not line.strip():
                continue
            idx, rest = line.split(",", 1)
            name, driver, mem = rest.rsplit(",", 2)   # names may contain commas; the last three fields do not
            out.append({"index": int(idx), "name": name.strip(), "driver": driver.strip(),
                        "memory_mib": int(mem) if mem.strip().isdigit() else None})
        return out
    except Exception:
        return []


def server_props(port):
    """The running server's /props: build_info, model_path, n_ctx and the chat template's sha256, or {"error"}."""
    try:
        base = port.rstrip("/") if isinstance(port, str) else f"http://127.0.0.1:{port}"   # str = --remote URL
        with urllib.request.urlopen(f"{base}/props", timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        if not isinstance(data, dict):
            return {"error": "/props is not a JSON object"}
        gen = data.get("default_generation_settings")
        gen = gen if isinstance(gen, dict) else {}
        tmpl = data.get("chat_template")
        return {
            "build_info": data.get("build_info"),
            "model_path": data.get("model_path"),
            "n_ctx": gen.get("n_ctx", data.get("n_ctx")),
            "chat_template_sha256": hashlib.sha256(tmpl.encode("utf-8")).hexdigest() if isinstance(tmpl, str) else None,
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def collect(model_file, binary):
    """Provenance known before the server starts: GGUF hash and size, server build, GPUs."""
    p = os.path.abspath(str(model_file))
    try:
        nbytes = os.path.getsize(p)
    except OSError:
        nbytes = None
    return {"gguf_sha256": gguf_sha256(p), "gguf_bytes": nbytes, "server": server_build(binary), "gpus": gpus()}
