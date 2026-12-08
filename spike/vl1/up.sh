#!/bin/bash
# VL1: copy files to lab-vl1-arm: up.sh <dest-dir> <files...>
d=$1; shift
exec scp -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR "$@" lab@$(cat $(dirname $0)/ip):$d/
