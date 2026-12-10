#!/bin/bash
# MF on lab-mf-arm: B0's setup, then SIFT1M from the public fvecs (as VS2/VL1 did) to B0's npy files.
O=~/mf/out; mkdir -p $O ~/data ~/b0
bash ~/b0/setup.sh > $O/setup.log 2>&1
echo "setup $(date +%T)" >> $O/setup.status
( cd ~/data && curl -sS -o sift.tar.gz ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz && tar xzf sift.tar.gz \
  && sha256sum sift.tar.gz > sift.sha && cd ~/b0 && ~/venv/bin/python -I b0.py prep \
  && echo "data $(date +%T)" >> $O/setup.status || echo "data FAILED" >> $O/setup.status ) > $O/data.log 2>&1
echo SETUP_DONE >> $O/setup.status
