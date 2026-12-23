#!/usr/bin/env bash
# One wattage: bandwidth bench + decode profile. Output to stdout (caller redirects).
w=$1
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO_DIR"
echo "WATTS=$w"
./build/bench_bw 2 2>/dev/null | grep -E "stream pass"
grep . /sys/class/drm/card1/device/pp_dpm_sclk | grep '\*' | tr -d '\n'; echo
bash hx/profile_decode.sh 2>&1 | grep -E '^(decode|spec decode|spec profile)|verify total|^   total' | sort | uniq -c
