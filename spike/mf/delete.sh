#!/bin/bash
# MF: delete lab-mf-arm, then list instances named lab-mf-arm (output filtered: no project number).
gcloud compute instances delete lab-mf-arm --zone=us-central1-a --quiet 2>&1 \
  | sed -E 's/[0-9]{8,}/<n>/g; s#projects/[^/ ]+#projects/<p>#g'
echo "list after delete:"
gcloud compute instances list --filter='name=lab-mf-arm' --format='value(name,zone.basename(),status)' 2>&1 \
  | sed -E 's/[0-9]{8,}/<n>/g; s#projects/[^/ ]+#projects/<p>#g'
echo "(end of list)"
