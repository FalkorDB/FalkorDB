#!/bin/bash
# VE1: delete lab-ve1-arm, then list instances named lab-ve1-arm (output filtered: no project number).
gcloud compute instances delete lab-ve1-arm --zone=us-central1-a --quiet 2>&1 \
  | sed -E 's/[0-9]{8,}/<n>/g; s#projects/[^/ ]+#projects/<p>#g'
echo "list after delete:"
gcloud compute instances list --filter='name=lab-ve1-arm' --format='value(name,zone.basename(),status)' 2>&1 \
  | sed -E 's/[0-9]{8,}/<n>/g; s#projects/[^/ ]+#projects/<p>#g'
echo "(end of list)"
