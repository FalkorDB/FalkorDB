#!/bin/bash
# AR2: delete lab-ar2-arm, then list instances named lab-ar2-arm (output filtered: no project number).
gcloud compute instances delete lab-ar2-arm --zone=us-central1-a --quiet 2>&1 \
  | sed -E 's/[0-9]{8,}/<n>/g; s#projects/[^/ ]+#projects/<p>#g'
echo "list after delete:"
gcloud compute instances list --filter='name=lab-ar2-arm' --format='value(name,zone.basename(),status)' 2>&1 \
  | sed -E 's/[0-9]{8,}/<n>/g; s#projects/[^/ ]+#projects/<p>#g'
echo "(end of list)"
