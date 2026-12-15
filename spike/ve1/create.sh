#!/bin/bash
# VE1: create lab-ve1-arm (t2a-standard-16, Debian 12 ARM, 100 GB, network gh-runner, 6 h then DELETE,
# the lab ssh key in its metadata). A copy of AR2's create.sh. Output filtered: long digit runs masked
# (no project number). The external IP goes to spike/ve1/ip.
D=$(cd "$(dirname "$0")" && pwd)
for z in us-central1-a; do
  gcloud compute instances create lab-ve1-arm --zone=$z --machine-type=t2a-standard-16 \
    --image-family=debian-12-arm64 --image-project=debian-cloud --boot-disk-size=100GB \
    --network=gh-runner --max-run-duration=6h --instance-termination-action=DELETE \
    --metadata=ssh-keys="lab:$(cat ~/.ssh/google_compute_engine.pub)" \
    --format='value(name,zone.basename(),status,networkInterfaces[0].accessConfigs[0].natIP)' 2>&1 \
    | sed -E 's/[0-9]{8,}/<n>/g; s#projects/[^/ ]+#projects/<p>#g'
  if gcloud compute instances list --filter='name=lab-ve1-arm' --format='value(name)' 2>/dev/null | grep -q lab-ve1-arm; then
    gcloud compute instances list --filter='name=lab-ve1-arm' --format='value(networkInterfaces[0].accessConfigs[0].natIP)' 2>/dev/null \
      | sed -E 's#projects/[^/ ]+#projects/<p>#g' > "$D/ip"
    echo "created in $z, ip $(cat "$D/ip")"; exit 0
  fi
done
echo "create failed"; exit 1
