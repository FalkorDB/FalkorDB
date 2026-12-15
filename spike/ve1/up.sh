#!/bin/bash
# VE1: copy files to lab-ve1-arm: up.sh <dest-dir> <files...>
D=$(cd "$(dirname "$0")" && pwd)
d=$1; shift
exec scp -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR "$@" lab@$(cat "$D/ip"):$d/
