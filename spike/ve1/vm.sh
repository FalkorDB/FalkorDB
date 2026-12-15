#!/bin/bash
# VE1: run a command on lab-ve1-arm with plain ssh (IP from spike/ve1/ip).
D=$(cd "$(dirname "$0")" && pwd)
exec ssh -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR -o ServerAliveInterval=30 lab@$(cat "$D/ip") "$@"
