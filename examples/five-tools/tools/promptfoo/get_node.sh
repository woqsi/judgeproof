#!/bin/bash
# MIT License. Copyright (c) 2026 Woq. See ../../LICENSE.
#
# promptfoo 0.125.x needs Node >= 22.22. If the system Node is older, fetch the
# official Node 22 LTS build from nodejs.org into <work dir>/node-dl, verify it
# against nodejs.org's SHASUMS256.txt, and print the path of its node binary.
# Nothing is installed system-wide.
set -euo pipefail
WORK="${1:?usage: get_node.sh <work dir>}"
V="${NODE_VERSION:-v22.23.5}"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) PLATFORM=darwin-arm64 ;;
  Darwin-x86_64) PLATFORM=darwin-x64 ;;
  Linux-x86_64) PLATFORM=linux-x64 ;;
  Linux-aarch64) PLATFORM=linux-arm64 ;;
  *) echo "unsupported platform" >&2; exit 1 ;;
esac
DIR="$WORK/node-dl"
BIN="$DIR/node-$V-$PLATFORM/bin/node"
if [ ! -x "$BIN" ]; then
  mkdir -p "$DIR"
  (
    cd "$DIR"
    # nodejs.org is reached directly, not through the dead proxy the run uses
    env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy \
      curl -sSfO "https://nodejs.org/dist/$V/node-$V-$PLATFORM.tar.gz"
    env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy \
      curl -sSfO "https://nodejs.org/dist/$V/SHASUMS256.txt"
    grep " node-$V-$PLATFORM.tar.gz\$" SHASUMS256.txt | shasum -a 256 -c - >&2
    tar -xzf "node-$V-$PLATFORM.tar.gz"
    rm "node-$V-$PLATFORM.tar.gz"
  )
fi
echo "$BIN"
