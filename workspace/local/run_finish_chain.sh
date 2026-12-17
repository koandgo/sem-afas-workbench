#!/bin/bash
# their direction-model finish: wait for the v3_clean run (it caches the fold models), then fc01 (per-start jump and ranker tables), then fc02 (direction models, thresholds 0 to 0.3)
cd /c/Users/koand/Projects/SEM-FASTGym/local/v3_run
while ! grep -q "^written" ../../outputs/run-logs/starts50_v3.log; do sleep 20; done
PY=/c/Users/koand/Projects/SEM-FASTGym/.venv/Scripts/python.exe
echo "fc01 start $(date +%H:%M:%S)" >> ../../outputs/run-logs/starts50_finish.log
$PY -I finish/fc01_patterns.py >> ../../outputs/run-logs/starts50_finish.log 2>&1
echo "fc02 start $(date +%H:%M:%S)" >> ../../outputs/run-logs/starts50_finish.log
$PY -I finish/fc02_skip.py >> ../../outputs/run-logs/starts50_finish.log 2>&1
echo "FINISH DONE $(date +%H:%M:%S)" >> ../../outputs/run-logs/starts50_finish.log
