#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
compiler="${CXX:-g++-16}"
if [[ ! -x ./breakout ]] || [[ -n "$(find . -maxdepth 1 \( -name '*.cpp' -o -name '*.hpp' \) -newer ./breakout -print -quit)" ]]; then
    "$compiler" -std=c++23 -O3 -march=native -fno-math-errno -DNDEBUG -pthread ./*.cpp -o breakout
fi
if [[ $# -eq 0 ]]; then set -- --watch; fi
exec ./breakout "$@"
