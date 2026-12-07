#!/bin/bash
# VS1: copy files to lab-vs1-arm: up.sh <dest-dir> <files...>
d=$1; shift
exec scp -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR "$@" lab@34.56.214.10:$d/
