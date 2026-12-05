#!/bin/bash
# B0 smoke: 20k, every driver path once (truth is 1M's, so recall is meaningless here).
export B0_N=20000 B0_OUT=$HOME/b0/smoke; mkdir -p $B0_OUT; cd ~/b0; P=~/venv/bin/python
for s in m0 m4 ours; do $P b0.py start $s; done
$P b0.py stop m4
for s in ours m0; do $P b0.py load $s && $P b0.py index $s && $P b0.py reads $s b0 smoke 10,20 && $P b0.py ingest $s 120; $P b0.py stop $s; done
echo SMOKE_DONE
