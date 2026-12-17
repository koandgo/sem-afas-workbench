#!/bin/bash
# sweep.sh TOTAL NAME1 CONFIG1 [NAME2 CONFIG2]: run sweeps side by side and print the tables.
cd /c/Users/koand/Projects/SEM-FASTGym; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; D=outputs/claude_agents; N=()
while [ $# -gt 0 ]; do .venv/Scripts/python.exe local/lab_m.py "$1" "$2" ${EVERY:-2} ${HALF_SET:-tune} ${W:-3} > $D/lab_m_$1.txt 2>&1 & N+=("$D/lab_m_$1.txt"); shift 2; done
wait; cat "${N[@]}"; date
