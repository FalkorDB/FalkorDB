#!/bin/bash
# AR2: copy a remote path from lab-ar2-arm: down.sh <remote> <local>
exec scp -r -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR lab@34.72.2.73:$1 $2
