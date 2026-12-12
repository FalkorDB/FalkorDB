#!/bin/bash
# R768: after the M 16 arms (run.sh's R768_DONE), M 32 for the built way: OB32 (ours, as OB) and RB32
# (rel at INDEX_WORKER_THREADS 8, not 0: at 0 workers RB's populate took 2,103 s at M 16, which does
# not fit the time left). Waits for the first runner, then runs run.sh OB32 RB32.
until grep -q R768_DONE ~/r768/out/status; do sleep 5; done
echo "chain32 start $(date +%T)" >> ~/r768/out/status
R768_REL_WORKERS=8 R768_WAIT_CAP=2400 bash ~/r768/run.sh OB32 RB32
