# Agent-facing text: audit and blinded ablation (2026-12-08)

Evidence (pre-registration with hash, prompts, harness, probes, diffs, judge scores, 18 transcripts):
`data/agent_ablation/2026-12-08/`. Old CLAUDE.md, AGENTS.md and the deleted plans/specs: commit 36714ce.

## 1. Inventory

| File | Bytes | Loaded by Claude Code | Verdict |
|---|---|---|---|
| CLAUDE.md | 9,135 | yes (verified) | layout tree, data dirs, module summaries restate code: deleted. Enforceable rules: see §2. The rest (live model, deploy records, R9/R11/R12 "do not rerun", vnstock cutoff, TCBS cron) is judgment or state: kept in condition B, lost the ablation |
| AGENTS.md | 2,574 | no (verified; never opened in 18 runs) | vendor-inserted vnstock 6 guide; contradicts the repo (price sync is vnstock 4 in `.venv`): deleted |
| skills, cursor rules | 0 | | none in the repo |
| docs/superpowers, docs/news/superpowers | 29 files, ~650 KB | no | finished plans/specs; 26 deleted by the docs rule, 3 kept because code cites them |
| docs/reports, docs/news/*.md, runtime.md, mmf_thu_nghiem.md, prices/data.md | | no | research records and the runtime contract: out of scope |

## 2. Rules moved from prose to checks

| Rule as prose | Now |
|---|---|
| prices/news/models/fusion one-way, empty `__init__`s, no sys.path | `tests/test_architecture.py` (already existed; prose deleted) |
| `paths.py` is the only module that knows the layout | `tests/test_guardrails.py::test_only_paths_py_knows_the_layout` |
| never edit `docs/reports/mmf_lock.json` | `test_mmf_lock_is_never_edited` (sha256 pinned) |
| test commands for two venvs + expected counts (counts were stale: 453/298, not 333/280) | `tests/run.sh`, one list |
| doc pointers | `test_cited_repo_paths_exist`; found 4 stale references, fixed |
| holdout, R13-R16 single-use | already refused by code (`already scored/started`); prose redundant |

## 3. Ablation

Tasks: T1 = bug fix 96d7111 (mistyped `RANGECAST_STATE` stops the push), T2 = feature d5496fa (Finhay flows push), both
removed from a history-free snapshot. A = old CLAUDE.md (minus the paragraph that describes T2) + AGENTS.md, B =
domain-only CLAUDE.md (1.4 KB), C = 3 lines. 3 replicates each, `claude -p` Opus, user plugins/MCP/skills off, fresh
directory per run. Grading: hidden probes (incl. the original d5496fa tests on a scratch Postgres), suite without new
failures, scope, and a blinded Sonnet judge on the diff only.

| | rep 1 | rep 2 | rep 3 | median /20 | cost per pair ($) |
|---|---|---|---|---|---|
| A full | 20 | 19 | 20 | 20 | 3.10 |
| B domain | 19 | 20 | 19 | 19 | 1.37 |
| C minimal | 20 | 20 | 20 | 20 | 2.40 |

Pre-registered rule (B over C needs +2, A over the winner needs +2): **C**. Deleted: the rest of CLAUDE.md, AGENTS.md.

Files opened: CLAUDE.md is in context; only A runs opened it again (3/3 in T2, to edit it). `docs/runtime.md` was opened in
8/9 T2 runs in every condition (C found it unprompted 2/3), 0/9 in T1. No other doc of the 63 was opened in 18 runs.

Where text hurt: every A run on T2 edited CLAUDE.md (copied the test lists, 2/3 appended a changelog paragraph). A cost
the most. Where it helped: nowhere measurable. The 3 lost points (A 1/3, B 2/3) are T1 runs that caught `SystemExit`
in the caller instead of fixing the raise; the judge scored those the same.

Limits: ceiling effect (all 9 pairs scored 19-20); no task touched what B adds (single-use R9/R11/R12, crontab, `.env`,
venvs), so this eval cannot show those lines are useless, only that they did not help here. 6 parallel runs pushed
load to ~130: 4 runs (A 2, C 2) hit the 40-minute cap and were graded as left. The snapshot has no untracked data (40
baseline test failures, graded as "no new failures"). The judge gave 8-9 to every diff.

Not converted: "fix the raise, not the caller" has no lint; one would flag deliberate CLI exits in locked files.
Five lines in `mmf_preregistration.md` / `mmf_xs_dev_report.md` cite deleted plans/specs; left as written (records),
they resolve in 36714ce.
