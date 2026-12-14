#!/usr/bin/env bash
# #4 step 1: dump MTP proposer inputs for training (students 0-4, calibration seeds) and held-out eval (students 5-9).
set -e
cd "$(dirname "$0")"
EXTRA_ARGS="--no-enable-prefix-caching" ./serve_q27_mtp.sh >/dev/null
docker logs -f bench-q27 > dump_server.log 2>&1 &
until curl -sf localhost:8000/v1/models >/dev/null; do docker ps -q -f name=bench-q27 | grep -q . || { echo EXITED; exit 1; }; sleep 10; done
grep -q "dumping proposer inputs" dump_server.log || { echo "dump patch not active"; exit 1; }
python3 dump_traces.py mtpopt/dump train mtp_cal | tail -1
python3 dump_traces.py mtpopt/dump eval mtp_base_a 5,6,7,8,9 0 | tail -1
touch mtpopt/dump/FLUSH
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' -d '{"model":"qwen27b","prompt":"flush","max_tokens":1}' >/dev/null
sleep 5
docker rm -f bench-q27 >/dev/null
: > mtpopt/active.env
ls mtpopt/dump | wc -l; du -sh mtpopt/dump
