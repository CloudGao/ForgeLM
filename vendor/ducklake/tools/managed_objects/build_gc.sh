#!/bin/sh
set -eu
# Run from the DuckLake source directory. Use the same DuckDB headers and library as the CLI.
build=$(realpath "$1")
out=$(realpath "$2")
src=$(dirname "$0")
c++ -std=c++17 -I duckdb/src/include "$src/object_gc.cpp" -L"$build/src" -lduckdb -Wl,-rpath,'$ORIGIN' -o "$out/object_gc"
strip -o "$out/libduckdb.so" "$build/src/libduckdb.so"
