#!/bin/bash
# VL1 on lab-gb1-arm: SIFT1M base from the public corpus, converted to raw little-endian f32
# (conv.py, as for VS1), checked against the Mac's sha256.
cd ~/vl1 && curl -sS -o sift.tar.gz ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz && tar xzf sift.tar.gz \
  && ~/venv/bin/python -I ~/vl1/conv.py sift/sift_base.fvecs sift1m_base.bin && sha256sum sift1m_base.bin > data.sha
echo "data exit $?" >> ~/vl1/data.status
