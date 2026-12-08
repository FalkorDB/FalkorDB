#!/bin/bash
# VL1: copy a remote path from lab-vl1-arm: down.sh <remote> <local>
exec scp -r -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR lab@$(cat $(dirname $0)/ip):$1 $2
