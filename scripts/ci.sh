#!/usr/bin/env bash
# Build, test and bundle one release. Runs inside ci/Dockerfile:
#   docker build -f ci/Dockerfile --output out .
# Leaves out/native/{uncrashed_agent.dll,inject.exe} and out/dist/{uncrashed-mcp-<version>.zip,SHA256SUMS}.
set -euo pipefail
cd "$(dirname "$0")/.."

version=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)
name=uncrashed-mcp-$version
stage=out/stage/$name
rm -rf out/native out/dist out/stage
mkdir -p out/native out/dist "$stage/native"

# 1. The agent and its injector are Windows PE files on every host (the game runs natively or under Proton).
zig cc -target x86_64-windows-gnu -O2 -Wno-date-time -shared -o out/native/uncrashed_agent.dll native/agent.c
zig cc -target x86_64-windows-gnu -O2 -municode -o out/native/inject.exe native/inject.c

# 2. Tests. The venv goes first on PATH because the launcher tests run ./uc, which falls back to python3.
python3 -m venv out/venv
PATH=$PWD/out/venv/bin:$PATH
pip install --quiet --editable '.[mcp]'
python -m unittest discover tests

# 3. Bundle: a checkout-shaped folder that runs as it is (./uc, uc.cmd), with the two binaries already built.
cp -r README.md pyproject.toml uc* docs src "$stage"
cp out/native/uncrashed_agent.dll out/native/inject.exe "$stage/native"
find "$stage" \( -name __pycache__ -o -name '*.egg-info' \) -prune -exec rm -rf {} +
chmod +x "$stage"/uc*
(cd out/stage && python -m zipfile -c "../dist/$name.zip" "$name")
(cd out/dist && sha256sum "$name.zip" > SHA256SUMS && cat SHA256SUMS)
