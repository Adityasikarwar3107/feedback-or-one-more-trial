#!/bin/sh
# run_parallel.sh SECONDS NAME...   searches the named certificates, five at a time
cd "$(dirname "$0")" || exit 1
tl=$1; shift; i=0; mkdir -p logs
for n in "$@"; do i=$((i+1)); ( timeout $tl python -B search_band_certificates.py $n 50 > logs/$n.txt 2>&1 || echo "stopped: $n" >> logs/$n.txt ) & [ $((i % 5)) -eq 0 ] && wait; done; wait
for n in "$@"; do tail -1 logs/$n.txt; done
