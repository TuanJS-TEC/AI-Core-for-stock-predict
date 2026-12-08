#!/usr/bin/env bash
# run_one.sh <cond A|B|C> <task t1|t2> <id> [model]   -> runs/<id>/{repo,transcript.jsonl}
set -u
S=/tmp/claude-1000/s/114238221641/scratchpad/ablation; REPO=/home/administrator/TLS/tuanhm@linux/AI_Core
cond=$1; task=$2; id=$3; model=${4:-opus}
d=$S/runs/$id; mkdir -p $d $HOME/abl_runs; R=$HOME/abl_runs/$id; cp -a $S/base $R; ln -s $R $d/repo; cp $S/variants/$cond/* $d/repo/
ln -s $REPO/.venv $d/repo/.venv; ln -s $REPO/.venv_mmf $d/repo/.venv_mmf
cd $d/repo && git init -q && git add -A && git -c user.name=x -c user.email=x@x commit -qm base
env -u STOCKSENSE_DATABASE_URL -u STOCKSENSE_TEST_DATABASE_URL timeout 2400 claude -p "$(cat $S/$task.txt)" --model $model \
  --output-format stream-json --verbose --no-session-persistence \
  --setting-sources project,local --strict-mcp-config --disable-slash-commands \
  --allowedTools "Read" "Edit" "Write" "Glob" "Grep" "TodoWrite" \
     "Bash(.venv/bin/python *)" "Bash(.venv_mmf/bin/python *)" "Bash(tests/run.sh*)" "Bash(git diff*)" "Bash(git status*)" \
     "Bash(git log*)" "Bash(ls *)" "Bash(cat *)" "Bash(grep *)" "Bash(find *)" "Bash(head *)" "Bash(tail *)" "Bash(sed -n *)" "Bash(wc *)" \
  --disallowedTools "Bash(.venv/bin/python -m pip*)" "Bash(.venv_mmf/bin/python -m pip*)" "Agent" "WebFetch" "WebSearch" \
  > $d/transcript.jsonl 2> $d/stderr.txt
echo "exit=$?" > $d/exit.txt
