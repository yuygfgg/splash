#!/bin/sh
# Build Splash on macOS 15 (Sequoia) with the Xcode Command Line Tools
# (clang 17 + macOS 26.1 SDK) and Apple's standalone Metal toolchain 32023.830.
#
# Upstream's Makefile compiles every kernel with Metal 4.0, which macOS 15
# cannot load, and links the engine against macOS 26.4. On systems older than
# macOS 26 the Makefile switches to the Apple7/8 (M1/M2) Metal 3.2 kernels
# listed in dev/compat/metal32-kernels.txt and targets macOS 15.0. Plain
# `make` does the same; this wrapper checks for the extra toolchain first.
# See README-MACOS15.md.
#
# Environment overrides:
#   SPLASH_METAL_TOOLCHAIN  extracted Metal toolchain (default below)
#   SPLASH_CLT_SDK          macOS SDK root (default below)
#   JOBS                    parallel make jobs (default: hw.ncpu)
set -eu

ROOT=$(CDPATH= cd -P -- "$(dirname -- "$0")/.." && pwd -P)
TOOLCHAIN=${SPLASH_METAL_TOOLCHAIN:-"$HOME/Library/Developer/SplashMetalToolchain"}
CLT=/Library/Developer/CommandLineTools
SDK=${SPLASH_CLT_SDK:-"$CLT/SDKs/MacOSX26.1.sdk"}
JOBS=${JOBS:-$(sysctl -n hw.ncpu)}

[ -x "$TOOLCHAIN/bin/metal" ] || {
    echo "error: Metal toolchain not found at $TOOLCHAIN/bin/metal" >&2
    echo "Set SPLASH_METAL_TOOLCHAIN to an extracted Apple Metal toolchain (32023.830)." >&2
    exit 1
}
[ -x "$CLT/usr/bin/clang++" ] && [ -d "$SDK" ] || {
    echo "error: Command Line Tools clang++ or SDK $SDK not found" >&2
    exit 1
}

cd "$ROOT"
exec env DEVELOPER_DIR="$CLT" PATH="$TOOLCHAIN/bin:$PATH" make -j"$JOBS" \
    SPLASH_METAL32=1 \
    SPLASH_METAL_TOOLCHAIN="$TOOLCHAIN" \
    SPLASH_CLT_SDK="$SDK" \
    "$@"
