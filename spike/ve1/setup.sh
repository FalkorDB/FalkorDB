#!/bin/bash
# VE1 on lab-ve1-arm: AR2's setup (B0's setup: apt, clang-23, rustc 1.100, venv; psutil), then SIFT1M
# from the public fvecs to B0's npy files and MF's 1,000-row UNWIND texts.
O=~/ve1/out; mkdir -p $O ~/data ~/b0 ~/mf
bash ~/b0/setup.sh > $O/setup.log 2>&1
~/venv/bin/pip install -q psutil >> $O/setup.log 2>&1
echo "setup $(date +%T)" >> $O/setup.status
( cd ~/data && curl -sS -o sift.tar.gz ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz && tar xzf sift.tar.gz \
  && sha256sum sift.tar.gz > sift.sha && cd ~/b0 && ~/venv/bin/python -I b0.py prep \
  && cd ~/mf && ~/venv/bin/python -I mf.py prep \
  && echo "data $(date +%T)" >> $O/setup.status || echo "data FAILED" >> $O/setup.status ) > $O/data.log 2>&1
echo SETUP_DONE >> $O/setup.status
