#!/bin/bash
# MW: copy a remote path from lab-mw-arm: down.sh <remote> <local>
exec scp -r -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR lab@34.68.181.210:$1 $2
