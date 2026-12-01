#!/usr/bin/env bash
# Runs ON a Lium pod (detached): build llama-server at the commit evalkit uses locally, fetch + sha256-check the
# benchmark GGUFs, and serve them for `evalkit.run --remote` (2.4.0). evalkit itself stays on the PC (datasets, Docker
# sandbox, scoring); the PC reaches these servers through `lium port-forward`.
# Server command lines come from evalkit's own models.server_args (lium/serve_cmds.sh, written by lium/pod_cmds.py), so the
# pod serves with the same flags as a local run, minus device pinning. Logs: /root/setup.log, /root/build.log,
# /root/server-<key>.log.   Start: lium scp <pod> lium/evalkit_pod.sh lium/serve_cmds.sh evalkit/data/inkling-nothink.jinja /root/
#                                 lium exec <pod> "ARCH=86 setsid nohup bash /root/evalkit_pod.sh > /dev/null 2>&1 &"
set -eu
exec >> /root/setup.log 2>&1
SHA=5a09582d80600fb5b0a8966e870061bddc8a3732          # llama.cpp-master on the PC: version 1.1.0-dev (build 153, commit 5a09582)
ARCH=${ARCH:-86}
stamp() { echo "$(date -u +%T) $*"; }
stamp "start: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
fetch() {   # repo file revision sha256 dest; xet ran ~140 MB/s on Lium vs 2-19 MB/s for plain curl (2026-11-29)
  { HF_XET_HIGH_PERFORMANCE=1 hf download "$1" "$2" --revision "$3" --local-dir /root/hfdl > "/root/dl-$2.log" 2>&1 \
      && mv -f "/root/hfdl/$2" "$5"; } \
    || curl -fL -sS --retry 5 --retry-delay 10 -C - -o "$5" "https://huggingface.co/$1/resolve/$3/$2"
  echo "$4  $5" | sha256sum -c - && touch "$5.ok"
  stamp "model $2: $( [ -f "$5.ok" ] && echo sha256 ok || echo SHA256 MISMATCH)"
}
( fetch unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_M.gguf 8078d149286eec7193795413b9e0643da6d11fa1 \
    78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae /root/inkling.gguf ) &
DL1=$!
( fetch unsloth/Qwen3.5-4B-GGUF Qwen3.5-4B-UD-Q4_K_XL.gguf main \
    b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7 /root/qwen4b.gguf ) &
DL2=$!
command -v cmake > /dev/null && command -v git > /dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential curl; }
if [ ! -x /root/llama/build/bin/llama-server ]; then
  rm -rf /root/llama && git init -q /root/llama && cd /root/llama
  git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$SHA" && git checkout -q FETCH_HEAD
  [ -f scripts/ui-assets.cmake ] && sed -i '/function(ui_validate_assets/,/^endfunction/ s/message(FATAL_ERROR/message(WARNING/' scripts/ui-assets.cmake || true
  export PATH=/usr/local/cuda/bin:$PATH
  jobs=$(( $(awk '/MemAvailable/ {print $2}' /proc/meminfo) / 2621440 )); [ "$jobs" -gt "$(nproc)" ] && jobs=$(nproc); [ "$jobs" -lt 1 ] && jobs=1
  stamp "build: $jobs jobs, arch $ARCH, $(nvcc --version | tail -1)"
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DGGML_NATIVE=ON -DGGML_CUDA_NCCL=OFF \
        -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_USE_PREBUILT_UI=OFF > /root/build.log 2>&1
  cmake --build build --target llama-server -j "$jobs" >> /root/build.log 2>&1
fi
stamp "build: ok ($(/root/llama/build/bin/llama-server --version 2>&1 | head -1))"
wait "$DL1" || true; wait "$DL2" || true
[ -f /root/inkling.gguf.ok ] && [ -f /root/qwen4b.gguf.ok ] || { stamp "SETUP FAILED: a model is missing or its sha256 differs"; exit 1; }
stamp "SETUP DONE: serving (see /root/serve_cmds.sh)"
cd /root && bash /root/serve_cmds.sh
