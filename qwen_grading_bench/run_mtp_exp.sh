#!/usr/bin/env bash
# One experiment: start the server with the given environment, run the identical benchmark, collect metrics.
#   usage: [MTPOPT_*=...] [MODEL=...] [SPEC=...] [EXTRA_ARGS=...] ./run_mtp_exp.sh <tag> [k] [bench args...]
set -u
TAG=$1; K=${2:-3}; shift 2 || shift $#
cd "$(dirname "$0")"
env | grep -E "^MTPOPT_" > mtpopt/active.env || : > mtpopt/active.env
echo "[$TAG] toggles: $(tr '\n' ' ' < mtpopt/active.env)"
./serve_q27_mtp.sh >/dev/null
docker logs -f bench-q27 > "exp_${TAG}_server.log" 2>&1 &
until curl -sf localhost:8000/v1/models >/dev/null; do
  docker ps -q -f name=bench-q27 | grep -q . || { echo "[$TAG] server exited"; tail -30 "exp_${TAG}_server.log"; exit 1; }
  sleep 10
done
sleep 5
if [ -s mtpopt/active.env ] && ! grep -q "\[mtpopt\] patched\|\[mtpopt\] dumping" "exp_${TAG}_server.log"; then
  echo "[$TAG] toggles set but no [mtpopt] patch line in the server log; aborting"; exit 1
fi
START=$(wc -l < "exp_${TAG}_server.log")
python3 bench.py --model qwen27b --tag "$TAG" --repeats 2 --workers 32 --timeout 7200 "$@" > "exp_${TAG}_bench.log" 2>&1
sleep 15
echo "[$TAG] $(tail -1 exp_${TAG}_bench.log)"
echo "[$TAG] $(python3 spec_metrics.py exp_${TAG}_server.log $START $K)"
grep -h "\[mtpopt\]" "exp_${TAG}_server.log" | sort -u | head -5
