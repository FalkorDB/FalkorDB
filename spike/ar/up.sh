#!/bin/bash
# AR: copy files to lab-ar-arm: up.sh <dest-dir> <files...>
d=$1; shift
exec scp -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR "$@" lab@104.198.155.132:$d/
