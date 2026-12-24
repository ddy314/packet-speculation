#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p tmp/native
"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O3 -fPIC -shared native/grid.cpp native/clock.cpp -o tmp/native/grid.part
mv tmp/native/grid.part tmp/native/grid.so
