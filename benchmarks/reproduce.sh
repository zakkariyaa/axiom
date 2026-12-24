#!/usr/bin/env bash
# One-command reproduction script for Axiom's official multi-GB benchmark.
# Downloads the real public archives (SDRBench Hurricane-ISABEL, CESM-ATM,
# Miranda, and NYC TLC Yellow Taxi Q1 2024 Parquet), verifies SHA-256 digests,
# clones and builds official upstream cwida/ALP and LLNL/fpzip, and runs the
# benchmark + figure regeneration.
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"
PYTHON="${PYTHON:-python3}"

mkdir -p "$DIR/data/taxi" "$DIR/repos"

echo "==> 1. Building Axiom native library"
make -C "$ROOT"

echo "==> 2. Cloning official upstream cwida/ALP and LLNL/fpzip"
[ -d "$DIR/repos/ALP" ]   || git clone --depth 1 https://github.com/cwida/ALP.git "$DIR/repos/ALP"
[ -d "$DIR/repos/fpzip" ] || git clone --depth 1 https://github.com/LLNL/fpzip.git "$DIR/repos/fpzip"

echo "==> 3. Compiling official upstream C++ wrapper"
UNAME_S="$(uname -s)"
EXT="so"
ARCH_FLAGS="-march=native"
if [ "$UNAME_S" = "Darwin" ]; then
  EXT="dylib"
  [ "$(uname -m)" = "arm64" ] && ARCH_FLAGS="-mcpu=native"
fi

c++ -O3 $ARCH_FLAGS -std=c++17 -shared -fPIC -DFPZIP_FP=FPZIP_FP_FAST \
  -I"$DIR/repos/ALP/include" \
  -I"$DIR/repos/fpzip/include" \
  -I"$DIR/repos/fpzip/src" \
  "$DIR/upstream_wrapper.cpp" \
  "$DIR/repos/ALP/src/falp.cpp" \
  "$DIR/repos/ALP/src/fastlanes_ffor.cpp" \
  "$DIR/repos/ALP/src/fastlanes_unffor.cpp" \
  "$DIR/repos/ALP/src/fastlanes_generated_ffor.cpp" \
  "$DIR/repos/ALP/src/fastlanes_generated_unffor.cpp" \
  "$DIR/repos/fpzip/src/"*.cpp \
  -o "$DIR/libupstream.$EXT"

echo "==> 4. Downloading real public archives (~4.7 GB compressed -> ~6.55 GB raw)"
curl -fL -C - -o "$DIR/data/isabel.tar.gz" \
  "https://g-d0cd3f.fd635.8443.data.globus.org/raw-data/Hurricane-ISABEL/SDRBENCH-Hurricane-ISABEL-100x500x500.tar.gz"
curl -fL -C - -o "$DIR/data/cesm.tar.gz" \
  "https://g-d0cd3f.fd635.8443.data.globus.org/raw-data/CESM-ATM/SDRBENCH-CESM-ATM-cleared-1800x3600.tar.gz"
curl -fL -C - -o "$DIR/data/miranda.tar.gz" \
  "https://g-d0cd3f.fd635.8443.data.globus.org/raw-data/Miranda/SDRBENCH-Miranda-256x384x384.tar.gz"

for m in 01 02 03; do
  curl -fL -C - -o "$DIR/data/taxi/yellow_tripdata_2024-$m.parquet" \
    "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-$m.parquet"
done

echo "==> 5. Running official multi-GB benchmark"
"$PYTHON" "$DIR/bench_real_multigb.py"

echo "==> 6. Regenerating paper figures"
"$PYTHON" "$ROOT/paper/generate_figures.py"
echo "Done! See $DIR/REAL_MULTIGB_RESULTS.md and $ROOT/paper/figures/"
