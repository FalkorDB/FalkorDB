#!/bin/bash
# VL1: run a command on lab-vl1-arm with plain ssh.
exec ssh -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR -o ConnectTimeout=10 -o ServerAliveInterval=30 lab@$(cat $(dirname $0)/ip) "$@"
