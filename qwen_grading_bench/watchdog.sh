#!/usr/bin/env bash
# Log memory every 2s; kill (not remove) the container if MemAvailable < 3 GiB.
C=${1:-bench-next-fp8}; LOG=${2:-memwatch.log}
while docker ps -q -f name=$C | grep -q .; do
  read av dirty wb <<<$(awk '/MemAvailable/{a=$2}/^Dirty/{d=$2}/^Writeback:/{w=$2}END{printf "%d %d %d", a/1048576, d/1048576, w/1048576}' /proc/meminfo)
  echo "$(date +%T) avail=${av}G dirty=${dirty}G writeback=${wb}G" >> $LOG
  if [ "$av" -lt 3 ]; then docker kill $C >/dev/null; echo "$(date +%T) KILLED (avail ${av}G)" >> $LOG; break; fi
  sleep 2
done
