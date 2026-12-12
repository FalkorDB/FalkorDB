#!/bin/bash
# AR2: run a command on lab-ar2-arm with plain ssh.
exec ssh -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR -o ServerAliveInterval=30 lab@34.72.2.73 "$@"
