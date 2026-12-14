#!/usr/bin/env bash
# One screening session: start the server (MODEL/SPEC from the environment), verify the patch, run screen.py.
#   usage: [MODEL=...] [SPEC=...] [SCREEN_K=3] ./run_screen_session.sh <name> <config specs...>
set -e
NAME=$1; shift
cd "$(dirname "$0")"
: > mtpopt/active.env
./serve_q27_mtp.sh >/dev/null
docker logs -f bench-q27 > "screen_${NAME}_server.log" 2>&1 &
until curl -sf localhost:8000/v1/models >/dev/null; do docker ps -q -f name=bench-q27 | grep -q . || { echo "[$NAME] EXITED"; exit 1; }; sleep 10; done
grep -q "EngineCore.*patched SpecDecodeBaseProposer" "screen_${NAME}_server.log" || { echo "[$NAME] patch inactive"; exit 1; }
python3 screen.py "screen_${NAME}_server.log" "screen_${NAME}_results.json" "$@" | sed "s/^/[$NAME] /"
