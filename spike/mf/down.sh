#!/bin/bash
# MF: copy a remote path from lab-mf-arm: down.sh <remote> <local>
exec scp -r -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR lab@34.45.255.153:$1 $2
