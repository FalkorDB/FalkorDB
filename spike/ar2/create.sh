#!/bin/bash
# AR2: create lab-ar2-arm (t2a-standard-16, Debian 12 ARM, 100 GB, network gh-runner, 6 h then DELETE,
# the lab ssh key in its metadata). Output filtered: long digit runs masked (no project number).
for z in us-central1-a us-central1-b us-central1-f; do
  gcloud compute instances create lab-ar2-arm --zone=$z --machine-type=t2a-standard-16 \
    --image-family=debian-12-arm64 --image-project=debian-cloud --boot-disk-size=100GB \
    --network=gh-runner --max-run-duration=6h --instance-termination-action=DELETE \
    --metadata=ssh-keys="lab:$(cat ~/.ssh/google_compute_engine.pub)" \
    --format='value(name,zone.basename(),status,networkInterfaces[0].accessConfigs[0].natIP)' 2>&1 \
    | sed -E 's/[0-9]{8,}/<n>/g; s#projects/[^/ ]+#projects/<p>#g'
  if gcloud compute instances list --filter='name=lab-ar2-arm' --format='value(name)' 2>/dev/null | grep -q lab-ar2-arm; then
    echo "created in $z"; exit 0
  fi
done
echo "create failed"; exit 1
