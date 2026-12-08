#!/usr/bin/env bash
S=/tmp/claude-1000/s/114238221641/scratchpad/ablation
xargs -P 6 -L 1 $S/run_one.sh < $S/jobs.txt
echo ALLDONE > $S/alldone.txt
