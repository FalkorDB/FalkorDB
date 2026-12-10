#!/bin/bash
# MF: copy files to lab-mf-arm: up.sh <dest-dir> <files...>
d=$1; shift
exec scp -i ~/.ssh/google_compute_engine -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o BatchMode=yes -o LogLevel=ERROR "$@" lab@34.45.255.153:$d/
