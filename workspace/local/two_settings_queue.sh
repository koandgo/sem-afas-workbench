#!/bin/bash
# one GPU job at a time; resumes where it stopped
cd "$(dirname "$0")/.."; export PYTHONUNBUFFERED=1
for s in raw corrected; do for m in known new; do .venv/Scripts/python.exe local/two_settings.py run $m $s $1 $2 || echo "$m $s stopped with an error"; done; done
echo "queue $1 to $2 finished $(date +%H:%M)"
