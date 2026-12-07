#!/bin/bash
# VS1: copy a remote path from lab-vs1-arm: down.sh <remote> <local>
exec scp -r -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR lab@34.56.214.10:$1 $2
