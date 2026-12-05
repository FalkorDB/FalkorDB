#!/bin/bash
# MW smoke: 20k, every driver path once (truth is 1M's, so recall is meaningless here).
export MW_N=20000 MW_OUT=$HOME/mw/smoke; mkdir -p $MW_OUT; cd ~/mw; P=~/venv/bin/python
$P mw.py run o4 o4 del > $MW_OUT/o4.log 2>&1; echo "o4 exit $?" >> $MW_OUT/status
$P mw.py run m4 m4 del > $MW_OUT/m4.log 2>&1; echo "m4 exit $?" >> $MW_OUT/status
echo SMOKE_DONE >> $MW_OUT/status
