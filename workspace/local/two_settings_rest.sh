#!/bin/bash
# full run, then the sensitivity runs on the first 10 starts
cd "$(dirname "$0")/.."; export PYTHONUNBUFFERED=1; PY=.venv/Scripts/python.exe
bash local/two_settings_queue.sh 1 100
for n in 1 0.7; do for m in known new; do NEARER=$n $PY local/two_settings.py run $m raw 1 10; done; done
echo "everything finished $(date +%H:%M)"
