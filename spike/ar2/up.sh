#!/bin/bash
# AR2: copy files to lab-ar2-arm: up.sh <dest-dir> <files...>
d=$1; shift
exec scp -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR "$@" lab@34.72.2.73:$d/
