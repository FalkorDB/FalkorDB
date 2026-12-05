#!/bin/bash
set -x
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -q
sudo apt-get install -y -q build-essential cmake redis-server python3-venv git curl wget pkg-config libssl-dev lsb-release gnupg ca-certificates software-properties-common rsync pigz
sudo systemctl stop redis-server; sudo systemctl disable redis-server
cd ~ && wget -q https://apt.llvm.org/llvm.sh && chmod +x llvm.sh && sudo ./llvm.sh 23
sudo apt-get install -y -q libomp-23-dev
curl -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain 1.100.0 --profile minimal
python3 -m venv ~/venv && ~/venv/bin/pip install -q numpy redis
echo SETUP_DONE
