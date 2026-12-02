#!/usr/bin/env bash
# Scripted GUI self-test. Usage: tools/selftest.sh [output-dir]
# A window appears on the desktop for about 15 seconds; it closes by itself.
set -u
cd "$(dirname "$0")/.."
out="${1:-/tmp/scs_selftest}"
log=/tmp/scs_selftest.log
rm -rf "$out"
timeout 150 .venv/bin/python -u -X faulthandler -m app --selftest "$out" > "$log" 2>&1
code=$?
grep -v -E "ulEscapeCode|^Extension modules|selftest: poll" "$log" | tail -45
echo "SELFTEST EXIT CODE: $code"
echo "files: $(ls "$out" 2>/dev/null | tr '\n' ' ')"
exit "$code"
