#!/bin/bash
# R768: copy a remote path from lab-r768-arm: down.sh <remote> <local>
exec scp -r -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR lab@34.10.225.140:$1 $2
