#!/bin/bash
# GB1 on lab-gb1-arm: SIFT1M base from the public corpus, converted to raw little-endian f32
# (conv.py, as for VS1), checked against the Mac's sha256.
cd ~/gb1 && curl -sS -o sift.tar.gz ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz && tar xzf sift.tar.gz \
  && ~/venv/bin/python -I ~/gb1/conv.py sift/sift_base.fvecs sift1m_base.bin && sha256sum sift1m_base.bin > data.sha
echo "data exit $?" >> ~/gb1/data.status
