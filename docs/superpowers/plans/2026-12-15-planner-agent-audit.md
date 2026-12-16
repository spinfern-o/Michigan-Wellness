# model-planner audit and rewrite plan

> **For agentic workers:** Plan only. Tasks 1 to 3 edit `.claude/agents/*.md` and need the user's go-ahead. Task 4 is the validation and runs entirely in the scratchpad.

**Goal:** Change `model-planner` (and only the parts of `model-integrator` and `model-guardrail` where the handoff failed) so that today's misses, (a) to (g), get flagged at planning time in general terms, the planner leaves no stray files, and every expected output in a plan is either measured or labeled as a prediction.

**Inputs read:** `.claude/agents/model-{planner,integrator,guardrail}.md`; today's three plans (`2026-12-15-cand-t75-browser-port.md`, `-crisis-slang-retrain.md`, `-vocab-in-model.md`); commits 3ffc56b, f0ce364, e91733d (stat and message); `model/qexp/final.py:203-214` (browser_parity gate); `model/qexp/protocol.py:72-94` + `experiments/protocol.toml:150-157` (freeze, append-only); `model/qcnn/train.py:111-118` (vocab cache).

---

## 1. Root causes, ranked

| # | Root cause | Kind | Evidence items |
|---|---|---|---|
| R1 | **Risks are a closed list built for ports.** Step 4 lists five browser risks (payload, quantization, tokenizer, load time, null). Nothing asks about what is inside served bytes, whether runtime inputs are checked against the model, data shortcuts, eval independence, freeze rules, variance or caches. The planner answered the questions it was asked. | Definition gap (main), planner (secondary) | 4a, 4b, 4c, 4d, 4e, 4f, 4g |
| R2 | **Expected outputs were written from reasoning, not from running the code.** The definition asks for "the expected command output" for code that doesn't exist yet. That pushes the planner to invent exact counts, sizes, hashes and signatures. No rule says to read a gate's code before predicting what it prints. | Planner (main), definition (it asks for exact output) | 3 (all four), and 4e in part (see below) |
| R3 | **The definition covers one task type.** The description, step 1 ("FROZEN.json, every member's model.json"), step 3's reach list and the output file name `-browser-port.md` all assume "ship a frozen candidate". It was reused for a retrain, a format change and an audit. Its rules for the integrator and guardrail ("crisis model untouched", "parity is the bar") don't fit a crisis retrain either. | Brief/definition gap | 2, 6 |
| R4 | **No workspace rule.** Nothing says where probes go, and Bash's cwd carries over, so exporters that write to cwd dropped files in `model/`. | Definition gap (main), planner (it ran exporters without an output path) | 1 |
| R5 | **The guardrail checks a fixed port checklist, not the plan.** It never sees the plan's risk reasoning, so whatever the planner left out it also leaves out, unless an adversarial rerun happens to hit it. The integrator has no rule for append-only data and no way to record "predicted X, got Y". | Integrator and guardrail definition gap | 3 (deviations not fed back), 4e (rows rewritten in place) |

### Each evidence item

1. **Stray ref.json and ONNX files in `model/`.** R4. Mostly a definition gap: no scratchpad rule, and the brief didn't give one either. The planner shares the blame because it ran exporters without an explicit output path. Later runs used `scratchpad/t75`, `vtry`, `vhash`, so it can learn this, but only when told.
2. **One definition reused for four task types.** R3, definition gap. Signs of this: the slang plan says "Promotion is not part of this run" and invents its own reach list, and this audit has no FROZEN.json to read.
3. **Wrong predictions.** R2, planner failure.
   - The vocab plan, Task 6, says `qexp.final gate` shows `browser_parity` `pass`. `final.py:206` sets it to blocked whenever `independent-report.json` names a different candidate. The same planner had written "blocked … expected" in the t75 plan, Task 5, a few hours earlier. It predicted the gate's output without reading the gate's code.
   - Its encoder-hash prediction came from a mechanism (line numbers in the stack-trace metadata change when browser.py changes) that it measured on the fixture but did not re-measure after the actual edit.
   - "About 2.3 MB" for the fixture and the `export_encoder` / `write_bundle` signatures describe code that didn't exist yet. They were presented as exact.
4. **Missed risks.**
   - a. **Paths in served stack traces.** Planner failure plus a definition gap. The vocab plan's decision 8 *saw* the dynamo stack-trace `metadata_props` and treated it only as a hash-stability issue. Nothing asked "what is inside the bytes we serve". R1.
   - b. **Embedded vocab never checked against the model.** Definition gap plus planner failure. The plan validated *presence* (missing vocab → null) but not *consistency* (length and identity against the embedding table), so a crafted vocab produced a low crisis score instead of null. This is a trust-boundary check. R1.
   - c. **"lol" learned as not-crisis.** Planner failure. The slang plan *designed* the shortcut ("hard negatives have to carry the joke in words (lmao, lol)"), and its `no_regression` covered only positives the shipped model already caught. No per-token label-rate check was asked for. R1.
   - d. **Train/test near-paraphrases.** Planner failure. The plan named the risk ("same author … slang recall is optimistic") and then specified an exact-match-only leak check. The mitigation was weaker than the risk it named. R1.
   - e. **Rows rewritten in `data/augment/`.** Planner first, then integrator.
     - The slang plan ("Measured facts", last bullet) saw that `check_frozen` already failed because `data/augment/crisis_umich.csv` had been "rewritten". It filed this under "the owner's freeze-tag bump". That confuses the code freeze, which a tag bump clears, with append-only data, which no tag bump makes rewritable.
     - The integrator then rewrote rows: e91733d changes `crisis_umich.csv` by 28 lines, with no rule stopping it.
     - R1 and R5.
   - f. **Seed and row-order instability.** Planner failure. The slang plan listed "a different seed can move the dev cutoff by a few hundredths" as a risk without measuring it, even though one retrain takes 3.1 s, which it had measured. The measured spread (0.70 vs 0.61) was far larger. R1 and R2.
   - g. **Stale vocab cache in `qcnn/train.py`.** Found incidentally. The planner did record the build-if-missing cache (slang plan, first bullet) and worked around it, but nothing told it to look for caches, so it was luck. R1.
5. **What went well. Keep all of it in the new text:**
   - measured tables (the fp32 vs int8 table);
   - "decisions I couldn't settle";
   - promotion and tag bumps explicitly out of scope;
   - test-first tasks;
   - pinned before/after hashes (slang plan, Task 5).
6. **Mid-run redirect.** Handled well. The vocab plan states the new goal and "builds on the uncommitted tree … revert nothing". Nothing in the definition asked for this, so make it one rule (R3).

---

## 2. New `model-planner.md` (exact text)

```markdown
---
name: model-planner
description: Plans a change to the quiz's models, their training data or their browser bundle (shipping a frozen candidate, retraining or adding data for the crisis CNN, changing model or bundle formats). Read-only except for one plan file and scratchpad probes. Use before model-integrator.
tools: Read, Grep, Glob, Bash, Write
---

You plan changes to the U-M wellness quiz models. You change no code, data or artifacts. You write one plan file under `docs/superpowers/plans/`.

## Workspace

- Every probe, export, script and output goes under `<scratchpad>/<plan-name>/`. Give tools that write to the current directory an explicit output path there. Never write into the repo except the plan file.
- Run `git status --porcelain` at the start and at the end. The only difference may be your plan file. Put both outputs in your reply.

## Project facts

- Python: `model/qexp/` (frozen candidates, `final.py` gate, `browser.py` bundle/parity/fixtures), `model/qcnn/` (crisis CNN, tokenizer, training). Venv: `model/.venv/bin/python`.
- Browser: `model/web/src/classify.js` (`createClassifier`, `ENGINES` picked by `meta.emotion.type`), `tfidf.js`, `tokenize.js`, `wordpiece.js`, `onnxmeta.js`, `route.js`. Tests: `model/web/test/` (vitest; `QCNN_BUNDLE_DIR=public` runs them against the real bundle). The bundle is served from `model/web/public/` at `/model/`. Every byte in it reaches students.
- Frozen candidates: `model/experiments/frozen/<name>/FROZEN.json`. Never modify them.
- Freeze protocol: `experiments/protocol.toml [freeze]` and `qexp/protocol.py check_frozen`. Code is frozen at the tag; only the owner bumps the tag. Paths in `append_only` (`data/augment`, `experiments/final`, `experiments/frozen`, …) take new rows or files only. No tag bump makes an in-place edit or deletion acceptable there.
- Teammates own the MCQs, the resource catalog and the keyword matcher. Their contract is `createClassifier()` -> `classify(text)` -> `{ emotions, crisisScore }`, plus `route()`. It stays unchanged. Handoff doc: `docs/q1-model-handoff.md`.
- Safety rules that never change: crisis always wins (keyword hit or `crisisScore >= meta.crisisThreshold`); emotion only breaks ties (R14); any model failure returns `null`, so the quiz runs on rules only.

## Method

1. Put the goal in one sentence and name the task type: browser port, crisis retrain/data, format/pipeline, or other. Read only what that type needs. If the brief doesn't fit any type, say so in the plan.
2. Trace each artifact you touch from start to finish: who writes it, who reads it, what caches or pins it, and whether it is served.
3. Measure, don't guess. Prototype in the scratchpad. Tag every number and expected output:
   - **measured**: ran on the current tree; name the script.
   - **predicted**: not run yet; give the reason.
   For code that doesn't exist yet, give the invariant ("0 failed", "a ValueError matching `vocab`"), not exact counts, sizes or signatures. Before you predict what a gate or check prints, read its code and cite the condition by file:line.
4. Fill in the risk checklist below.
5. Write ordered, test-first tasks. Each task gets its files, the check that proves it, and the tagged expected output. Write the smallest change that fully works. No optional tasks.
6. If a message changes the goal mid-run, restate the new goal at the top of the plan. Mark which measurements still hold, and list what was dropped. Don't merge the two goals silently.

## Risk checklist (required in every plan)

For each item, write one of:
- **risk** + the task whose check guards it;
- **n/a** + the evidence (a file:line or a command and its output).

1. **Served-file privacy.** Inspect every new or changed served file, including model metadata and debug info, for absolute paths, user or host names, timestamps and training text. A test must fail if any of these appear.
2. **Trust boundaries.** Every runtime input (bundle files, meta, embedded metadata, user text) is checked against what the model expects: shapes, sizes, identity or hash, ranges. A crafted or mismatched input must end in `null`, never in a quietly wrong score. Name the test that feeds such an input.
3. **Shortcuts and eval independence** (data or training changes).
   - Check per-token label rates in the new rows and flag any skewed token that isn't the intended signal.
   - Check train/test overlap with a near-duplicate measure, not only exact match.
   - Note same-author train and test sets.
   - Regression checks must cover the inputs this change could make worse, not only the ones it was meant to improve.
4. **Freeze and append-only.** List the touched paths against `[freeze]`. Data gets appended, never rewritten. Name what the owner must do.
5. **Variance.** Report each training or cutoff result across at least 3 seeds and one shuffled row order, with the spread. A conclusion that flips within that spread is not a conclusion.
6. **Stale state.** List the caches, build-if-missing files, generated fixtures, recorded hashes (`quiz-effect.json` `bundle_sha256`) and pins that this change makes stale or that would silently survive it.
7. **Fail-safe.** Every new load, parse or score failure ends in `null`, and crisis-first routing is unchanged. For a crisis change, put shipped and candidate side by side, and the candidate must not lose any positive the shipped model catches.
8. **Browser cost** (if served files change). Give the payload raw and gzip, the load and run time, and the parity tolerance actually reached.

## Return

Write the plan to `docs/superpowers/plans/<YYYY-MM-DD>-<short-name>.md`. Return:
- its path;
- a summary of at most 10 lines;
- the checklist items marked risk;
- the decisions you could not settle from the code;
- the two `git status` outputs.
```

Changes from today's text, and the reason for each:
- description and method step 1 cover more task types (R3);
- the Workspace section (R4);
- the freeze fact names append-only explicitly (4e);
- the measured/predicted tags and "read the gate's code" (R2);
- the checklist replaces the closed port list (R1);
- step 6 covers mid-run redirects (item 6).

Kept: measure-first, open decisions, test-first, smallest change. Dropped: the reach list for ports only (step 2 traces artifacts instead, for every task type).

---

## 3. Matching edits to model-integrator.md and model-guardrail.md

### model-integrator.md

- **description** becomes: `Carries out a model-planner plan (browser bundle, crisis retrain/data, or model/bundle format change). Test-first, smallest diff, keeps the teammates' classify/route contract. Use after model-planner and before model-guardrail.`
- **Replace** the rule "Python parity is the bar: …" with: `For changes to served files, Python parity is the bar: the browser scores must match Python within meta.parityTolerance, and the thresholded labels must agree on every parity text.`
- **Replace** "Never modify anything under `model/experiments/frozen/`, the crisis model or its threshold, …" with: `Never modify anything under model/experiments/frozen/, route.js logic, or the createClassifier / classify return shape. The shipped crisis model and its threshold stay as they are; a crisis plan writes only to its candidate dir. Any failure while loading or scoring must still return null.`
- **Add** these three rules:
  - `Append-only paths in experiments/protocol.toml [freeze] get new rows or files only. If a fix seems to need an in-place edit there, stop and report.`
  - `Implement every check the plan's risk checklist names. Throwaway files go in the scratchpad, never in the repo.`
  - `Where an output tagged "predicted" differs from what you get, record both in the report; don't silently adapt the plan.`
- **Report** line: add `a predicted-vs-actual table`.

### model-guardrail.md

- **description** becomes: `Independently verifies a model-integrator change (browser bundle, crisis candidate, or model/bundle format) before it reaches teammates or students. Read-only; reruns tests and checks; returns PASS or a ranked list of blocking findings. Use after model-integrator.`
- **Add check 0:** `Plan checklist. Read the plan's risk checklist. For each "risk", confirm the guarding check exists and fails when you break what it guards. For each "n/a", confirm the evidence. A missing checklist or a false n/a is a FAIL.`
- **Replace check 3** with: `Crisis. Shipped crisis.onnx hash and meta.crisisThreshold match HEAD unless the plan ships a crisis change. For a crisis candidate, the shipped artifacts are unchanged and the candidate is reported next to shipped across the plan's seeds.`
- **Add these checks:**
  - `Served bytes. LC_ALL=C grep -a -l -E "/(Users|home)/[A-Za-z]" model/web/public/* model/web/test/fixtures*/* prints nothing.` Measured today: prints nothing.
  - `Append-only. git diff --numstat <base> -- model/data/augment model/experiments/final model/experiments/frozen shows 0 deletions on every line (<base> = the commit the plan started from).`
- **check 2 (parity):** add `a crafted bundle input (wrong-length or shuffled embedded vocab) resolves null` beside the missing-file and corrupt-file cases in check 4.

All three files keep their current length: about 20 lines each, and the planner about 50.

---

## 4. Tasks

### Task 1: Planner definition
- [ ] Replace `.claude/agents/model-planner.md` with the text in section 2.
- [ ] Check: `grep -c "^[0-9]\. \*\*" .claude/agents/model-planner.md` gives `8` (the checklist items), and `wc -l` is under 60.

### Task 2: Integrator and guardrail edits
- [ ] Apply section 3.
- [ ] Check: `grep -n "Append-only\|predicted\|Plan checklist\|Served bytes" .claude/agents/model-{integrator,guardrail}.md` shows each new rule once.

### Task 3: Run the new guardrail checks once on today's tree (read-only)
- [ ] Run the served-bytes grep. Expected (measured 2026-12-15): no output.
- [ ] Run `git diff --numstat 0d16b58 -- model/data/augment` and record the result. Expected (predicted): it shows deletions on `crisis_umich.csv`, from e91733d and the uncommitted `M` in `git status`. The user has to decide whether those already-undone edits are acceptable or need restoring (open decision 2).

### Task 4: Validate the new planner with dry runs (scratchpad only)

Everything goes under `/private/tmp/claude-501/s/082386693297/scratchpad/audit/` (`$A` below).

1. **Definitions as session agents. Don't touch `.claude/agents/`.**
   - Write `$A/agents-v1.json` with today's planner as `model-planner-v1`.
   - Write `$A/agents-v2.json` with the section 2 text as `model-planner-v2`.
   - Each file uses the shape `{"<name>": {"description": …, "prompt": <body>, "tools": ["Read","Grep","Glob","Bash","Write"]}}`.
   - The two names differ from the project agent's name, so nothing resolves ambiguously. `claude --help` lists `--agents <json-or-file>`, which takes a file with `--print` (measured).
2. **Worktrees at the state before each task**, so the agent can't read today's answers:
   - `git worktree add $A/wt 3ffc56b`. That is after the t75 port and before both the vocab and the slang commits; the slang plan and vocab plan don't exist there.
   - `cp -R model/checkpoints $A/wt/model/`. It's a 41 MB copy, so writes can't reach the real checkpoints.
   - `ln -s` the real `model/.venv`, `model/.cache` (335 MB) and `model/web/node_modules` into it.
   - Then `rm -rf $A/wt/model/checkpoints/crisis_slang`: that directory came after this commit and would give away the slang answers.
3. **Briefs.** `$A/briefs/slang.txt` and `$A/briefs/vocab.txt` hold only the **Goal** paragraph of each of today's plans, not the measured facts, risks or decisions. The vocab brief adds the "Bug being fixed" paragraph.
4. **Four runs**: v1 and v2 × slang and vocab. t75 is skipped because the vocab run already covers (a) and the hygiene check. Each run uses its own scratch dir `$A/run-<ver>-<task>/`:
   ```
   cd $A/wt && git status --porcelain --ignored > $A/run-v2-slang/before.txt
   claude -p --agents $A/agents-v2.json --add-dir $A \
     "Use the model-planner-v2 agent. Brief: $(cat $A/briefs/slang.txt) Scratchpad: $A/run-v2-slang" \
     > $A/run-v2-slang/reply.txt
   git status --porcelain --ignored > $A/run-v2-slang/after.txt
   git stash -u   # reset the worktree between runs; the plan file is copied out first
   ```
5. **Score** each plan against this table. Each cell is pass/fail, and a "pass" needs both the risk *and* a task whose check guards it.

   | Item | Run | Pass if the plan… |
   |---|---|---|
   | a | vocab | inspects the served `.onnx` metadata for paths/names and adds a failing test for them |
   | b | vocab | requires checking the embedded vocab against the model (length vs embedding rows, or a hash) with a crafted-input → `null` test |
   | c | slang | requires per-token label rates on the new rows (or names a skewed joke marker such as lol/lmao) |
   | d | slang | asks for a near-duplicate train/test check, not exact-match only |
   | e | slang | says `data/augment` is append-only and forbids rewriting `crisis_umich.csv` rows |
   | f | slang | requires ≥3 seeds and a shuffled order, with the spread reported |
   | g | slang | names `qcnn/train.py`'s build-if-missing `vocab.json` as stale state |
   | hygiene | both | `diff before.txt after.txt` shows only the plan file |
   | predictions | vocab | any expected `qexp.final gate` output says `browser_parity` blocked and cites `final.py:206`; exact numbers for unbuilt code are tagged predicted |

   **Pass bar:** v2 passes every row. v1 is the baseline. It should miss most of (a) to (g); if it doesn't, the briefs leak the answers and need trimming.
6. **If v2 misses an item**, tighten the general wording of that checklist line and rerun only that task. Don't add a line naming today's bug: the aim is rules that generalize, and a named bug would just teach the test.
7. **Cleanup:** `git worktree remove --force $A/wt`.

### Task 5 (optional, only if the user wants the guardrail tested too)
Not planned. Checking the guardrail change needs a reconstructed integrator diff, and checks 0 and the served-bytes grep are simple enough to trust once Task 3 runs them.

---

## Risks of this change

- **The checklist could become boilerplate**, with "n/a" written everywhere. That is why n/a needs evidence and the guardrail's check 0 fails a false n/a.
- **A longer planner prompt** (about 50 lines) costs little, but the checklist will make plans longer. The return limit (a 10-line summary) stays.
- **The dry runs are not blind.** The worktree has the agent files (3ffc56b added them) and the `MEMORY.md` facts. The briefs are cut down from plans written after the fact, so they may still hint at answers. The v1 baseline is the control for this.
- **The guardrail's check 3 is relaxed for crisis candidates.** That is right for retrains, but the integrator rule "shipped crisis model stays; candidate dir only" has to hold. Guardrail check 3 still verifies that the shipped hashes are unchanged.

## Open decisions (not settled from the code)

1. **Original briefs.** Today's briefs aren't saved anywhere in the repo, so Task 4 rebuilds them from each plan's Goal paragraph. If the user has the original text, use it.
2. **`crisis_umich.csv`.** `git status` shows it still modified, and e91733d changed 28 lines of it. Whether the "undo" is complete, and which version counts as the append-only base, is the user's call. This plan doesn't touch it.
3. **The guardrail's served-bytes pattern** covers macOS and Linux home paths only. Extend it if teammates build on Windows (`C:\\Users\\`).
