#!/bin/bash
cd ~/r1 && bash run_main.sh > run_main.out 2>&1 && bash run_m16.sh > run_m16.out 2>&1 && bash run_ours.sh > run_ours.out 2>&1
echo "ALL_EXIT $?" >> run_ours.out
