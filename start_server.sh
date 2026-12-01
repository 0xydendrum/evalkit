#!/bin/bash
# Start the lab's model server: Gemma 4 26B-A4B on 127.0.0.1:8091 (alias "local", 4 slots x 16k context).
# Usage: ./start_server.sh   (log goes to logs_server.txt; stop with: pkill llama-server)
set -e
cd "$(dirname "$0")"
# The Unsloth llama-server build needs the CUDA libs, or it silently runs on CPU.
export LD_LIBRARY_PATH="$HOME/cuda-12.9/lib64:${LD_LIBRARY_PATH:-}"
server="$HOME/Dump/Tools/llama.cpp/build/bin/llama-server"
args=(
    "-m" "$HOME/Dump/Models/huggingface/gguf/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"
    "--host" "127.0.0.1" "--port" "8091" "--alias" "local" "--jinja"
    "--api-key-file" ".secrets/llama_api_key"
    "-np" "4" "-c" "65536" "-ngl" "99" "--n-cpu-moe" "18" "--no-webui"
)
"$server" "${args[@]}" > logs_server.out.txt 2> logs_server.txt &
echo "llama-server starting; ready when logs_server.txt shows 'listening on http://127.0.0.1:8091' (~20 s)"
