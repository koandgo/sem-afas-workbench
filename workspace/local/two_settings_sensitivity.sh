#!/bin/bash
# waits for the sensitivity runs, then scores them on the first 10 starts per sample
cd "$(dirname "$0")/.."; export PYTHONIOENCODING=utf-8
until grep -q "everything finished" outputs/run-logs/two_settings_100.log; do sleep 10; done
{ for n in 0.5 0.7 1; do echo "value kept per extra step: $n (0.5 is the version used, 1 is no penalty)"; NEARER=$n .venv/Scripts/python.exe local/two_settings.py report 1 10 | grep "raw stop80"; done; } > outputs/two_settings/sensitivity.txt
