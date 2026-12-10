#!/bin/bash
# MF: run a command on lab-mf-arm with plain ssh.
exec ssh -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR -o ServerAliveInterval=30 lab@34.45.255.153 "$@"
