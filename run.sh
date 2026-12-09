#!/usr/bin/env bash
set -euo pipefail
BIN="/mnt/sandbox/cow-cfd-3d/target/release/cow-cfd-3d"
if [[ ! -x "$BIN" ]]; then
    export PATH="$HOME/.cargo/bin:$PATH"
    cd "$(dirname "$0")"
    cargo build --release
fi
exec "$BIN" "$@"
