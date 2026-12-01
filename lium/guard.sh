#!/usr/bin/env bash
# Remove a Lium pod when an evalkit run ends (result.json written or its process gone) or at a hard deadline.
# Usage: bash lium/guard.sh <pod> <run dir> <evalkit pid> <deadline, e.g. "21:30">   (log: lium/logs/guard.log)
POD=$1 RD=$2 PID=$3 END=$(date -d "$4" +%s)
until [ -f "$RD/result.json" ] || ! kill -0 "$PID" 2>/dev/null || [ "$(date +%s)" -ge "$END" ]; do sleep 60; done
echo "$(date +%T) run ended or deadline reached: result.json=$([ -f "$RD/result.json" ] && echo yes || echo no) pid_alive=$(kill -0 "$PID" 2>/dev/null && echo yes || echo no)"
lium rm "$POD" -y && echo "$(date +%T) removed $POD"
pkill -f '^bash lium/tunnel.sh' ; pkill -f '^ssh -N -p 40309'
lium ps
