# Model agents

Five project agents in `.claude/agents/` handle changes to the quiz's models, training data and browser bundle. Claude Code loads them at session start; an edited definition takes effect in the next session.

| Agent | Writes | Use for | Not for |
|---|---|---|---|
| `model-planner` | one plan in `docs/superpowers/plans/` | any model, data, bundle or format change, before code | teammates' quiz code; verifying finished work |
| `model-integrator` | code, data, fixtures, `model/web/public/` | carrying out a plan, test-first | work without a plan |
| `model-security` | nothing | data handling, privacy, licences, trust boundaries and supply chain, after the integrator | planning, fixing or general correctness |
| `model-guardrail` | nothing | independent PASS/FAIL before anything is committed | planning or fixing |
| `model-learn` | the lesson's owner (only when asked) | recording a durable lesson after a PASS | one-off facts |

## Workflow

1. **Plan.** `model-planner` measures in the scratchpad, answers the 8-item risk checklist, and writes ordered test-first tasks plus `- [ ]` acceptance criteria. Plan status: `draft`.
2. **Build.** `model-integrator` follows the plan, ticks the criteria its checks prove, records predicted-vs-actual, and sets status `implemented`. It never edits append-only data in place (retire rows via `data/augment/retired.csv`).
3. **Secure.** `model-security` checks that no sensitive text entered the repo, a report or an LLM prompt; that licences are respected; and that every new input fails closed.
4. **Verify.** `model-guardrail` reruns everything, checks every ticked criterion and every checklist answer, and attacks the trust boundaries. FAIL goes back to the integrator with the findings; repeat until PASS.
5. **Learn.** `model-learn` routes what the work taught to code + test, README, handoff doc, protocol or memory.
6. **Commit and freeze.** The owner reviews and commits. Changes to frozen paths need a new freeze tag: set `[freeze] tag` in `model/experiments/protocol.toml`, commit, then `git tag` that commit (in that order, because `protocol.toml` is itself frozen).

Promotion of a crisis model is never part of a run: it needs the owner and CAPS.

## Evaluating a change to an agent

Agent definitions are tested like code: run the old and new definition on the same real brief and compare.

- Run each version as a session agent (`claude -p --agents <json> --agent <name>`), never by editing `.claude/agents/`.
- Use a standalone clone cut at a commit before the work the brief describes: `git clone --no-local`, check out that commit, delete every later ref and tag, `git reflog expire --expire=now --all && git gc --prune=now`, and confirm a later commit is gone with `git cat-file -e <sha>`. A `git worktree` is not enough: it shares the real repo's history, and commit messages leak the answers. Also remove gitignored answers (candidate checkpoints) and deny reads of the real repo's answer paths in the run's `--settings`.
- The old definition is the control: if it also passes, the brief gives the answers away. Grade blind: a separate agent scores the two plans as A and B, with the labels swapped between rounds.
- Result on 2026-12-15 (slang brief, clean clone at 57a4512): new planner 6/6, old planner 2/6 (missed the label-shortcut, near-duplicate, append-only and variance checks).
- Score each plan against the audit's pass table (`docs/superpowers/plans/2026-12-15-planner-agent-audit.md`, section 4): the known risks flagged with a guarding task, no stray files (`git status` before and after), and gate predictions that match the gate's code.
