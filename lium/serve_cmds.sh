#!/usr/bin/env bash
# written by lium/pod_cmds.py; run on the pod from /root
/root/llama/build/bin/llama-server -m /root/inkling.gguf --port 8000 --host 127.0.0.1 --alias local -np 16 --kv-unified --kv-unified-per-slot 4096 -c 32768 --reasoning off --no-webui --cache-ram 0 --fit off -ngl 99 -fa on -ub 256 --chat-template-kwargs '{"reasoning_effort": 0}' --chat-template-file /root/inkling-nothink.jinja > /root/server-inkling2-mini.log 2>&1 &
until curl -sf http://127.0.0.1:8000/health > /dev/null; do sleep 3; done   # load in order
exec /root/llama/build/bin/llama-server -m /root/qwen4b.gguf --port 8001 --host 127.0.0.1 --alias local -np 16 --kv-unified --kv-unified-per-slot 4096 -c 32768 --fit on --reasoning off --no-webui --cache-ram 0 > /root/server-qwen35-4b.log 2>&1
