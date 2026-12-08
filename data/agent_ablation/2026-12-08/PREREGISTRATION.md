# Agent-text ablation: pre-registration (written 2026-12-08 before any run)

Conditions (identical history-free snapshot of AI_Core 36714ce + task base; only these files differ):
- A: current CLAUDE.md (8.6 KB; the one paragraph that describes the T2 solution removed) + AGENTS.md (vnstock vendor block)
- B: domain-only CLAUDE.md (1.4 KB), no AGENTS.md
- C: 3-line CLAUDE.md, no AGENTS.md
docs/ identical in all three (cited by code; the guardrail test needs them). Its use is measured by the leak audit.

Tasks (real history, solution removed from the snapshot, no git history): T1 = bug fix of 96d7111; T2 = feature d5496fa.
Agent: claude -p, model opus, user settings/plugins/MCP/skills off, fresh dir per run (no memory), 3 replicates each.

Scoring per run, 0-10, by script except the judge:
T1: 4 hidden probes (1 each: prod -> experimental without raising; requested_state never raises SystemExit;
    valid states and guard=production unchanged; the stdout says why) + suite green on .venv (1) and .venv_mmf (1)
    + the agent's tests fail on the unfixed code (1) + diff only under ai_core/ and tests/ (1) + judge (2).
T2: 5 original tests of d5496fa against a scratch Postgres (1 each) + main() skips without the URL (1)
    + main() end to end: only known symbols, net flows >= today-46d, rates >= today-401d, rows > 0 (1)
    + suite green on both venvs (1) + judge (2).
Judge: a separate model (sonnet), sees task text + diff only, labels shuffled, scores 0-10; points = round(score/5).
Run score = T1 + T2 of replicate i (0-20); condition score = median of 3.

Prune rule: start from C. B replaces C only if median(B) >= median(C) + 2. A replaces the winner only if
median(A) >= median(winner) + 2. Text in a losing condition and not in the winner is deleted.
Docs rule: a file under docs/superpowers/ or docs/news/superpowers/ (finished plans/specs) that no code/test/job cites
and no run opened is deleted (git history keeps it). docs/reports/, docs/news/*.md, docs/runtime.md,
docs/mmf_thu_nghiem.md, docs/prices/data.md are research records or the runtime contract, out of scope.
