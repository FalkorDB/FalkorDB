#!/bin/bash
# VE1: copy a remote path from lab-ve1-arm: down.sh <remote> <local>
D=$(cd "$(dirname "$0")" && pwd)
exec scp -r -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR lab@$(cat "$D/ip"):$1 $2
