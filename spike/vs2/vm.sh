#!/bin/bash
# VS2: run a command on lab-vs2-arm with plain ssh.
exec ssh -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR -o ConnectTimeout=10 -o ServerAliveInterval=30 lab@$(cat $(dirname $0)/ip) "$@"
