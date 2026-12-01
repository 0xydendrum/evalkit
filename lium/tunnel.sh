#!/usr/bin/env bash
# Keep an SSH tunnel to a Lium pod's llama-servers alive (lium port-forward only reaches the pod's exposed ports).
# Usage: bash lium/tunnel.sh <ssh port> <ip> <known_hosts file> <local:remote> [<local:remote> ...]
# Reconnects within ~5 s after a drop; stop it with: pkill -f '^bash lium/tunnel.sh'
P=$1 IP=$2 KH=$3; shift 3
L=(); for m in "$@"; do L+=(-L "127.0.0.1:${m%%:*}:127.0.0.1:${m##*:}"); done
while true; do
  ssh -N -p "$P" -o StrictHostKeyChecking=accept-new -o "UserKnownHostsFile=$KH" -o ForwardAgent=no -o ForwardX11=no \
      -o ServerAliveInterval=15 -o ServerAliveCountMax=8 -o ExitOnForwardFailure=yes -o ConnectTimeout=20 "${L[@]}" "root@$IP"
  echo "$(date +%T) tunnel dropped (exit $?), reconnecting"; sleep 5
done
