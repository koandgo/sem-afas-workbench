#!/bin/bash
# our search, both settings, both signals, on the 2,000 standard starts (one after another: they share the GPU)
cd /c/Users/koand/Projects/SEM-FASTGym
for s in known new; do for g in raw corrected; do
  /c/Users/koand/Projects/SEM-FASTGym/.venv/Scripts/python.exe -I local/two_settings50.py run $s $g 1 50 >> outputs/run-logs/starts50_two_settings.log 2>&1
done; done
echo ALL DONE >> outputs/run-logs/starts50_two_settings.log
