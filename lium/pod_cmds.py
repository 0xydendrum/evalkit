"""Write lium/serve_cmds.sh: the pod's llama-server command lines, from evalkit's own server_args (2.4.0).
Same flags as a local run with N slots, minus device pinning; model and template paths point at /root.
    .venv/bin/python lium/pod_cmds.py inkling2-mini=8000 qwen35-4b=8001 --slots 16"""
import argparse
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evalkit import models  # noqa: E402

POD_FILES = {"inkling2-mini": "/root/inkling.gguf", "qwen35-4b": "/root/qwen4b.gguf"}


def pod_args(key, port, slots):
    m = models.BY_KEY[key]
    a = models.server_args(m, port, slots)
    a[a.index("-m") + 1] = POD_FILES[key]
    if "--device" in a:                       # one GPU on the pod; the PC's P40 pinning does not apply
        i = a.index("--device")
        del a[i:i + 2]
    if "--chat-template-file" in a:
        i = a.index("--chat-template-file")
        a[i + 1] = "/root/" + Path(a[i + 1]).name
    return ["/root/llama/build/bin/llama-server"] + a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serve", nargs="+", help="<model key>=<pod port>")
    ap.add_argument("--slots", type=int, default=16)
    a = ap.parse_args()
    lines = ["#!/usr/bin/env bash", "# written by lium/pod_cmds.py; run on the pod from /root"]
    keys = [s.split("=") for s in a.serve]
    for k, port in keys[:-1]:
        lines.append(f"{shlex.join(pod_args(k, int(port), a.slots))} > /root/server-{k}.log 2>&1 &")
        lines.append(f"until curl -sf http://127.0.0.1:{port}/health > /dev/null; do sleep 3; done   # load in order")
    k, port = keys[-1]
    lines.append(f"exec {shlex.join(pod_args(k, int(port), a.slots))} > /root/server-{k}.log 2>&1")
    out = Path(__file__).with_name("serve_cmds.sh")
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
