#!/bin/bash
# VA: run a command on lab-va-arm with plain ssh.
exec ssh -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR -o ConnectTimeout=10 -o ServerAliveInterval=30 lab@35.223.160.10 "$@"
