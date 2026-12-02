# Q1 Emotion Classifier Experiment Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an agent-driven experiment loop. Each round it proposes a new idea, trains and scores it under a fixed dev protocol, logs the result, and continues until a candidate reaches the loop target, macro-F1 ≥ 0.85, on data the loop never trained or selected on. Shipping is a separate decision: the production gates below are judged on real student answers, and when there is no independent holdout the result is reported as a synthetic-benchmark score.

**Architecture:** A new package, `model/qexp/`, sits next to the shipped `model/qcnn/` and reuses its labels, tokenizer, checkpoints and CLIs. Every tunable value lives in `model/experiments/protocol.toml`. Every trial is declared in the append-only `model/experiments/trials.toml` and committed before it runs. Each round, a Claude Code session follows `model/experiments/AGENT.md` under `/loop`: it reads `python -m qexp.loop status`, writes the next batch of trial configs, runs them, and confirms or stops. The harness checks the budget, the frozen files (against a git tag the owner creates), data integrity and the confirmation limit before every batch. The loop session runs with Claude Code deny rules, and the holdout is reachable only through a `--holdout` flag that a human passes. This is tamper-evident, not tamper-proof: an agent with shell access can break the rules, but `run-batch` then refuses to continue and the git history shows what changed.

**Tech Stack:** Python 3.14 (the existing `model/.venv`), scikit-learn 1.9, PyTorch 2.15, numpy, scipy, tomllib, pytest. sentence-transformers is optional and used only for the encoder family. On the JS side: Node 24, vitest, and the existing `model/web/src/route.js`.

**Spec:** `docs/superpowers/specs/2026-12-01-q1-emotion-experiment-spec.md`. The owner amended it on 2026-12-01: "this should be a fully working agentic workflow where it tests differing ideas and tests until the model reaches a 95 percent or more accuracy. the combined f1 model scoring". This plan reads that as "loop on macro-F1 until the target", with plateaus switching the kind of idea instead of ending the search. On 2026-12-01 the owner set the loop target to **0.85** (`search.target`) and adopted the production gates in the section below.

## What the repository shows (evidence behind the deviations below)

Repo review on 2026-12-01; each item was checked against the files or recomputed.
- The 140-row benchmark is `model/data/umich_emotion_eval.csv` (sha256 `7df40bd5…`). Support: anger 21, disgust 20, fear 23, joy 25, sadness 23, surprise 24, neutral 18. 14 rows are multi-label. No code reads it or `umich_emotion_dev.csv` (120 rows).
- `umich_emotion_seed.csv` has 504 train, 6 dev and 4 test rows. The train rows are a template grid: 12 campus locations × 7 labels × ~6 rows, all single-label and lowercase. The dev and benchmark files are written in a different style. Labels never pair `neutral` with another label.
- **0.488 is reproducible only from the saved checkpoint.** `checkpoints/emotion_ft.pt` (sha256 `dd665f5c…`) at cutoff 0.20 scores 0.48842. Re-running the fine-tune gives 0.4889 on CPU and 0.4894 on MPS. Checkpoints are gitignored, `finetune.main` has no `--device` flag (`qcnn/finetune.py:32-39`) and defaults to MPS (`qcnn/train.py:39`), and `requirements.txt` is unpinned.
- **0.685 has no code and no record.** Three TF-IDF configurations land within 0.003 of it. The closest one that matches "word and character" is word(1,2)+char_wb(2,5), sublinear TF, LogisticRegression C=10, trained on seed train, cutoff 0.20, which scores 0.687.
- The `emotion_ft` scores in `export/metrics.json` are artifacts of 6- and 4-row splits: 0.571 = 4/7 and 0.857 = 6/7.
- On 140 rows the bootstrap 95% CI is about ±0.07. Fixing one row moves macro-F1 by about 0.005. A model at 0.960 has CI [0.932, 0.982], so the CI clears 0.95 only when the point estimate is about 0.975 or higher. The best configuration measured so far scores about 0.72–0.77.
- `route.js:12-20` uses emotion only to break ties between equal rule scores, excludes `neutral`, and has no emotion cutoff. **Changing a cutoff cannot change quiz results.** No real resource catalog exists; the only one is in `route.test.js`.
- The browser runs only the ONNX TextCNN (`classify.js:20` requires 7 labels and maxLen 64). `web/public/` does not exist. `export_all` would refuse because the crisis entry in metrics.json has no `n_dev_pos` (`export.py:58-60`).
- Crisis false-positive rate is now measured only on 25 hand-written negatives per split, because `train.py:96` sets dev/test `n_neg` to 0. A split with no negatives divides by zero at `train.py:130`.

## Spec deviations (decided here, with reasons)

1. **Phase 1:** The 0.488 baseline is the saved checkpoint, identified by its hash. Re-running it from a clean checkout is recorded separately on CPU. For TF-IDF, the configuration above is declared the baseline. Its mismatch with 0.685 is written to `DISCREPANCY.md` before any trial runs, which the spec allows ("or identifies the discrepancy").
2. **Dev protocol:** The dev score is cross-fitted out-of-fold macro-F1 on the 120 `umich_emotion_dev.csv` rows. All 514 seed rows are always training data. The seed dev/test splits (6 and 4 rows) are too small to measure anything. The 140-row benchmark is never used for training or selection; it only confirms a candidate (at most `max_confirmations` times) and gives the synthetic final score.
3. **Stopping (owner amendment):** The search runs until a candidate is confirmed at ≥ `search.target` (0.85) or the budget runs out. The spec's plateau rule (three consecutive batches each gaining < 0.005) now switches to the next idea category, and the search stops only when every category has plateaued. `max_trials` is a safety cap kept in the protocol. The baseline trial's dev score is the reference for the first batch's gain.
4. **"Reached the target" means confirmed**, not just a dev score. A dev score ≥ 0.85 triggers freeze-and-confirm on the benchmark. Only the independent holdout and the production gates can support a claim about real students.
5. **Phase 5 grouping:** The existing data has no participant IDs. Dev folds are grouped by near-duplicate clusters. The holdout carries `participant_id`, and the final bootstrap resamples participants.
6. **Phase 6:** Ranking impact is measured through the tie-break. The measurement is blocked until a team-made resource catalog and scenario judgments exist. Browser parity applies only if the frozen candidate is a TextCNN. Any other family needs a follow-up deployment plan, because Q1 text must stay on the device. The spec's Phase 6 cell ends with "Routing code"; this plan reads that as "routing code is not changed here".

## Realism (read before running)

The original 0.95 would have meant at most about 15 wrong label decisions out of 980 on the benchmark, which is why the owner lowered it. 0.85 still means at most about 45 wrong decisions out of 980 (roughly 20 or fewer misread rows). Today the best is about 0.72–0.77. Most benchmark labels are inferred from the situation, not stated: 0/24 surprise rows and 0/20 disgust rows contain a cue word. A model can't get much closer to the gold labels than two humans get to each other, which is why Task 5 measures human agreement first. The loop is built to try model, data and ensemble ideas, and it records honestly when they plateau. Reaching 0.85 probably needs data ideas, such as more training rows in the dev and benchmark style, and not only model changes. If those fail, the loop ends with `stop_exhausted` and an error analysis saying what to change next.

## Production gates (owner decision, 2026-12-01)

Shipping is judged on real student answers. Q1 text is never logged or sent, so nothing can be measured after launch, and the pre-launch holdout is the only evidence. Every value below lives in `protocol.toml` under `[production]`. `python -m qexp.final gate` (Task 11) checks each one and writes `experiments/final/production-gate.json`, recording each gate as `pass`, `fail` or `blocked` (missing input).

**Emotion model**, scored on the independent holdout (`evidence = "independent"`):

| Gate | Value |
|---|---|
| Macro-F1 | ≥ 0.70, lowered to (annotator A-vs-B macro-F1 − 0.05) when human agreement is below 0.75 |
| 95% CI lower bound | ≥ 0.65 |
| Each emotion's F1 | ≥ 0.60, with ≥ 30 positives per emotion in the holdout |
| Compared with the shipped CNN (`t02`, frozen as `shipped`) | paired-bootstrap difference CI lower bound > 0 |
| Quiz ranking | candidate hit@3 ≥ rules-only hit@3 (no worse than no model) |

**Crisis model**, under its own protocol:

| Gate | Value |
|---|---|
| Recall | 95% Wilson lower bound ≥ 0.95, so all of at least 73 held-out positives must be caught |
| False positive rate on ordinary answers, including sad, stressed and idioms | ≤ 0.05 |
| CAPS sign-off on the examples and the threshold | recorded in `experiments/final/caps-signoff.md` |

**Ship requirements:** Python and browser scores agree within 1e-4 on the same inputs; the `qcnn.export` gate passes; the model runs only on the device; rules plus keywords remain the fallback. These starting values are proposals: CAPS owns the crisis numbers, and the emotion numbers are revisited once human agreement is measured.

## Global Constraints

- Label order is `qcnn.data.LABELS` = `["anger","disgust","fear","joy","sadness","surprise","neutral"]`. Import it; never retype it.
- Macro-F1 is `sklearn.metrics.f1_score(average="macro", zero_division=0)` over all 7 labels with prediction rule `prob >= threshold`, the same as `qcnn.train.macro_f1`.
- Loop target: macro-F1 **≥ 0.85** (`search.target`, owner decision 2026-12-01; the spec's table said "exceeds 0.95"). Shipping requires the production gates below, not the loop target.
- Spec values live in `protocol.toml`, not in code: batch size 4, minimum gain 0.005, patience 3 batches, CNN cutoff 0.20, historical scores 0.488 and 0.685 compared at 3 decimals, 95% CI. Code reads every threshold, seed, path, budget and grid from the protocol. Test fixtures may use literals.
- `qexp.trials run-batch` refuses to run while `protocol.toml`, `trials.toml` or `data/` has uncommitted changes. A trial's config is immutable once it has run.
- Experiments train on CPU only (`--device cpu`). Seeds come from `protocol.seed` = 13, which matches the 13 hardcoded in `qcnn`.
- Holdout text and labels never enter the repo, the loop agent's workspace or any LLM prompt. They are reached only through an explicit `--holdout DIR` argument that a human passes when scoring. The directory must be outside the repo.
- The loop agent never edits labels in `data/*.csv` and never opens `data/umich_emotion_eval.csv`. Label fixes are human-only (Task 6). A label fix ends the current experiment: the owner sets a new `runs_dir` and freeze tag, which starts a new budget by explicit decision.
- Every model family returns all-zero scores for text with no tokens (`qcnn.tokenize.tokenize(text) == []`), as `qcnn.export.predict` and `classify.js` already do.
- `route.js`, `classify.js` and the shipped `qcnn` training defaults are unchanged, except for the two fixes this plan names: the `finetune --device` flag and the crisis zero-negatives guard.
- Dependencies: the experiment environment is pinned in one lock, `model/requirements.lock`. Task 8 installs the encoder dependencies constrained by that lock and re-freezes it before the protocol is frozen.
- All commands run from `model/` with `.venv/bin/python`.

## Review Focus

1. **A label with few or no positives in a fold** (surprise and disgust are rare in mixed rows). Per-label thresholds fall back to the global threshold below `min_pos_per_label_threshold`, macro-F1 still averages all 7 labels, and support is reported. Tested in Task 2.
2. **Text with no tokens** (`""`, `"   "`, `"🙂🙂"`). Every family returns zeros, the row predicts no labels and counts in `mean_labels_per_row`, and nothing crashes. Tested in Tasks 3 and 8.
3. **Near-duplicates across folds, or augmentation rows copied from dev or benchmark text.** A near-duplicate cluster stays in one fold, and an augmentation file with a near-duplicate of any dev or benchmark row is rejected. Tested in Task 7.
4. **Holdout misuse:** a holdout directory inside the repo, files changed after freezing, or a second final evaluation. Each is refused with a message naming the cause. Tested in Tasks 5 and 9.
5. **The same config run twice, or a config edited after it ran.** Re-running gives bit-identical out-of-fold predictions; editing a config after it ran is rejected by `validate` and `run-batch`. Tested in Task 7.

---

## File Structure

| Path | Responsibility |
|---|---|
| `model/requirements.lock` | `pip freeze` of the experiment venv |
| `model/experiments/protocol.toml` | Every tunable value; frozen by the owner's tag `exp-freeze-1` before trial t01 |
| `model/experiments/loop-settings.json` | Claude Code deny rules for the loop session |
| `model/experiments/trials.toml` | Append-only `[[batch]]` list with category, hypothesis and trials |
| `model/experiments/AGENT.md` | Loop playbook for one iteration |
| `model/experiments/HOLDOUT_PROTOCOL.md` | Human procedure for collecting and labeling the holdout |
| `model/experiments/runs/…` | Trial records (committed; model artifacts gitignored) |
| `model/experiments/frozen/<name>/` | Frozen candidates: `FROZEN.json` committed, weights gitignored and hashed |
| `model/experiments/final/` | Final reports and quiz-effect results |
| `model/qexp/protocol.py` | Load and validate the protocol, resolve paths, hashes, provenance, clean-tree gate |
| `model/qexp/metrics.py` | Scores, threshold selection, cross-fitting, grouped and paired bootstrap |
| `model/qexp/models.py` | Model families behind one interface; registry |
| `model/qexp/reproduce.py` | Phase 1 reproduction |
| `model/qexp/holdout.py` | Phase 3 validation, agreement, freeze and loading |
| `model/qexp/audit.py` | Phase 2 manifest, near-duplicate groups, review sample |
| `model/qexp/data.py` | Pool loading, folds, data-integrity check |
| `model/qexp/trials.py` | Trial configs, runner, records, leaderboard, error report |
| `model/qexp/loop.py` | Pure stop/continue policy plus `status` |
| `model/qexp/final.py` | Freeze, confirm, evaluate, per-scenario scores |
| `model/qexp/crisis.py` | Crisis report with Wilson intervals |
| `model/data/MANIFEST.json`, `groups.csv`, `ambiguous.csv`, `ANNOTATION_GUIDE.md` | Phase 2 outputs (the review sample is written outside the repo) |
| `model/web/scripts/rank-eval.mjs` | Phase 6 ranking comparison through `route()` |
| `model/tests/test_qexp_*.py`, `model/tests/fixtures/qexp/` | Python tests and a fixture protocol |
| `model/web/test/rank-eval.test.js` | JS test |

Relative paths in a protocol file resolve against the protocol file's grandparent directory. That is `model/` for `experiments/protocol.toml`. The test fixtures load the repo protocol and override `_root` with a temp directory.

---

### Task 1: Pinned environment, protocol file, provenance

**Files:**
- Create: `model/requirements.lock`, `model/experiments/protocol.toml`, `model/qexp/__init__.py`, `model/qexp/protocol.py`, `model/tests/conftest.py`, `model/tests/fixtures/qexp/dev.csv` (35 rows, 5 single-label rows per label, split `dev`), `model/tests/fixtures/qexp/bench.csv` (14 rows, 2 per label, split `test`), `model/tests/test_qexp_protocol.py`
- Modify: `model/qcnn/finetune.py:32-43` (add `--device`), `model/tests/test_finetune.py`, `model/.gitignore`, `model/README.md` (replace the stale "seed CSVs are empty" section; add an Experiments section)

**Interfaces:**
- Produces: `PROTOCOL: Path`; `load_protocol(path: Path = PROTOCOL) -> dict` (adds `"_root": Path`); `resolve(protocol: dict, rel: str) -> Path`; `sha256_file(path: Path) -> str`; `provenance(protocol: dict) -> dict` with keys `git_commit, git_dirty, python, platform, packages, protocol_sha256`; `require_clean(paths: list[Path]) -> None` (raises `RuntimeError`); CLI `python -m qexp.protocol hash FILE...`.

- [ ] **Step 1: Write the protocol file** with exactly these sections. Values come from the spec, the amendment and the evidence above. `[external_sha256]` is filled in Step 7.

```toml
schema = 1
seed = 13
runs_dir = "experiments/runs"

[data]
seed_csv = "data/umich_emotion_seed.csv"      # every split is training data
dev_csv = "data/umich_emotion_dev.csv"        # selection rows, scored out-of-fold
benchmark_csv = "data/umich_emotion_eval.csv" # 140-row synthetic benchmark: confirmation and final only
augment_dir = "data/augment"
goemotions_dir = ".cache"
manifest = "data/MANIFEST.json"
groups = "data/groups.csv"

[external_sha256]

[provenance]
packages = ["torch", "scikit-learn", "numpy", "scipy", "pandas", "onnx", "onnxruntime", "sentence-transformers"]

[reproduce]
checkpoint = "checkpoints/emotion_ft.pt"
checkpoint_sha256 = ""          # full hash, Step 7
cutoff_cnn = 0.20
decimals = 3
historical = { cnn = 0.488, tfidf = 0.685 }
retrain_dir = "experiments/runs/baseline/ckpt"
[reproduce.tfidf]               # declared baseline; the historical config is not recoverable
family = "tfidf_lr"
tokenizer = "sklearn"
features = "word+char"
word_ngram = [1, 2]
char_ngram = [2, 5]
sublinear_tf = true
min_df = 1
C = 10.0
class_weight = "none"
estimator = "logreg"
max_iter = 2000
threshold_mode = "fixed"
threshold = 0.20
train_splits = ["train"]

[defaults.all]                  # data options every trial inherits
use_seed = true
goemotions_n = 0
augment = []
[defaults.tfidf_lr]
tokenizer = "qcnn"
features = "word+char"
word_ngram = [1, 2]
char_ngram = [2, 5]
sublinear_tf = true
min_df = 1
C = 10.0
class_weight = "none"
estimator = "logreg"
max_iter = 2000
threshold_mode = "global"
threshold = 0.5
[defaults.cnn_ckpt]
checkpoint = "experiments/runs/baseline/ckpt/emotion_ft.pt"
checkpoint_sha256 = ""          # each cnn_ckpt trial must set it; validation rejects ""
threshold_mode = "global"
threshold = 0.5

[dev_protocol]
folds = 5
threshold_grid = [0.05, 0.95, 0.05]   # start, stop, step (inclusive)
min_pos_per_label_threshold = 5
near_dup_cosine = 0.6

[search]
target = 0.85
max_trials = 96
batch_size = 4
min_gain = 0.005
patience_batches = 3
categories = ["linear", "data", "encoder", "ensemble"]
max_confirmations = 3
baseline_trial = "t01"

[final]
bootstrap_resamples = 10000
ci = 0.95
participant_column = "participant_id"

[holdout]
lock = "experiments/holdout.lock.json"
min_support_per_label = 30

[production.emotion]
macro_f1 = 0.70
ci_lower = 0.65
per_label_f1 = 0.60
min_support_per_label = 30
agreement_floor = 0.75          # below this, macro_f1 gate = agreement - agreement_margin
agreement_margin = 0.05
compare_to = "shipped"          # frozen name of the CNN that ships today (t02)
[production.crisis]
recall_ci_lower = 0.95
max_fpr = 0.05
signoff = "experiments/final/caps-signoff.md"
[production.ship]
parity_tolerance = 1e-4

[audit]
review_per_label = 20
top_ngrams = 20

[crisis]
checkpoint = "checkpoints/crisis.pt"
seed_csv = "data/crisis_seed.csv"
```

- [ ] **Step 2: Write the failing tests** in `model/tests/test_qexp_protocol.py`:

```python
def test_repo_protocol_has_spec_values():
    p = load_protocol()
    s = p["search"]
    assert (s["target"], s["batch_size"], s["min_gain"], s["patience_batches"]) == (0.85, 4, 0.005, 3)
    assert p["reproduce"]["historical"] == {"cnn": 0.488, "tfidf": 0.685}
    assert p["reproduce"]["cutoff_cnn"] == 0.20 and p["final"]["ci"] == 0.95

def test_missing_section_rejected(tmp_path):
    (tmp_path / "x").mkdir(); f = tmp_path / "x" / "p.toml"; f.write_text("seed = 1\n")
    with pytest.raises(ValueError, match="search"):
        load_protocol(f)

def test_root_is_protocol_grandparent():
    assert load_protocol()["_root"] == PROTOCOL.parent.parent

def test_resolve_uses_root(fixture_protocol):
    assert resolve(fixture_protocol, fixture_protocol["data"]["seed_csv"]).exists()

def test_sha256_file(tmp_path):
    (tmp_path / "f").write_bytes(b"abc")
    assert sha256_file(tmp_path / "f") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

def test_provenance_records_commit_and_packages():
    pv = provenance(load_protocol())
    assert len(pv["git_commit"]) == 40 and isinstance(pv["git_dirty"], bool)
    assert pv["packages"]["scikit-learn"] and "sentence-transformers" in pv["packages"]  # None if absent
```

`tests/conftest.py` provides the `fixture_protocol` fixture:
1. Copy `tests/fixtures/umich_emotion_seed.csv`, `fixtures/qexp/dev.csv` and `fixtures/qexp/bench.csv` into `tmp_path/data/` under the repo's file names.
2. Load the repo protocol.
3. Set `_root = tmp_path`, `dev_protocol.folds = 3`, `final.bootstrap_resamples = 200` and `search.max_trials = 8`.

Every path then resolves inside `tmp_path`. Later tasks extend this fixture in place: Task 4 adds a tiny checkpoint, and Task 7 runs the audit into `tmp_path/data/`.

- [ ] **Step 3: Run and confirm failure.** Run `.venv/bin/python -m pytest tests/test_qexp_protocol.py -v`. Expected: FAIL with `ModuleNotFoundError: qexp`.
- [ ] **Step 4: Implement `model/qexp/protocol.py`.** `REQUIRED = ("seed", "runs_dir", "data", "reproduce", "dev_protocol", "search", "final", "holdout")`. Package versions come from `importlib.metadata.version` (None when the package is missing). Git state comes from `subprocess.run(["git", ...], check=True)`.
- [ ] **Step 5: Add `--device` to `qcnn/finetune.py:main`** and pass it to `finetune(..., device=a.device)`. Add `test_main_accepts_device_cpu(ckpt)` to `tests/test_finetune.py`. It calls `main(["--ckpt-in", …, "--seed", str(SEED), "--ckpt-out", str(out), "--metrics", str(ckpt/"m.json"), "--device", "cpu"])` and asserts that `out` exists.
- [ ] **Step 6: Run** `.venv/bin/python -m pytest -q`. Expected: all pass, old and new.
- [ ] **Step 7: Pin the environment and fill in the hashes.** Run `.venv/bin/pip freeze > requirements.lock`, then `.venv/bin/python -m qexp.protocol hash .cache/*.tsv .cache/emotions.txt .cache/ekman_mapping.json .cache/glove.6B.100d.txt checkpoints/emotion_ft.pt`. Paste the hashes into `[external_sha256]` (keyed by file name) and `reproduce.checkpoint_sha256`. Expected: the checkpoint hash starts with `dd665f5c`. Then back up the only copy of the 0.488 checkpoint: `cp -p checkpoints/emotion_ft.pt checkpoints/emotion_ft.0488.bak.pt`. Check that the copy has the same hash.
- [ ] **Step 8: Update `.gitignore`.** Add `.DS_Store`, `experiments/runs/**/ckpt/`, `experiments/frozen/**/*.joblib`, `experiments/frozen/**/*.pt`, `experiments/frozen/**/*.npy` and `experiments/cache/`. In the README, document `pip install -r requirements.lock` and point to `experiments/AGENT.md`.
- [ ] **Step 9: Commit:** `git add -A model/qexp model/experiments/protocol.toml model/requirements.lock model/qcnn/finetune.py model/tests model/.gitignore model/README.md && git commit -m "feat(qexp): protocol, provenance, pinned env; finetune --device"`

### Task 2: Metrics, thresholds, bootstrap

**Files:** Create `model/qexp/metrics.py`, `model/tests/test_qexp_metrics.py`

**Interfaces:**
- Consumes: `qcnn.data.LABELS`.
- Produces:
  - `score(y_true: np.ndarray[bool N×7], y_pred: np.ndarray[bool N×7]) -> dict`, with keys `macro_f1, exact_match, mean_labels_per_row, n, per_label{label:{precision,recall,f1,support,fp,fn}}`.
  - `threshold_grid(spec: list[float]) -> np.ndarray`.
  - `pick_thresholds(probs, y, *, mode: "fixed"|"global"|"per_label", fixed: float, grid, min_pos: int) -> np.ndarray[7]`.
  - `cross_fit(probs, y, folds: np.ndarray[int], **pick_kwargs) -> tuple[np.ndarray[bool], dict[int, list[float]]]`. Rows with fold −1 are ignored.
  - `bootstrap(y, pred, groups: list[str], *, n: int, seed: int, ci: float, pred_b=None) -> dict`, with keys `macro_f1, ci` and, when `pred_b` is given, `diff, diff_ci` (a minus b).

- [ ] **Step 1: Write the failing tests:**

```python
def test_score_matches_qcnn_macro_f1():
    rng = np.random.default_rng(0); p = rng.random((50, 7)); y = rng.random((50, 7)) > 0.7
    assert score(y, p >= 0.5)["macro_f1"] == pytest.approx(macro_f1(torch.tensor(p), torch.tensor(y.astype(float))))

def test_score_counts():
    y = np.array([[1,0,0,0,0,0,0],[0,1,0,0,0,0,0]], bool); pr = np.array([[1,0,0,0,0,0,0],[1,1,0,0,0,0,0]], bool)
    s = score(y, pr)
    assert s["exact_match"] == 0.5 and s["mean_labels_per_row"] == 1.5
    assert s["per_label"]["anger"] == pytest.approx({"precision": 0.5, "recall": 1.0, "f1": 2/3, "support": 1, "fp": 1, "fn": 0})

def test_grid_inclusive():
    g = threshold_grid([0.05, 0.95, 0.05]); assert len(g) == 19 and g[0] == 0.05 and g[-1] == 0.95

def test_rare_label_falls_back_to_global():
    rng = np.random.default_rng(1); p = rng.random((60, 7)); y = p > 0.6; y[:, 6] = False; y[:2, 6] = True
    t = pick_thresholds(p, y, mode="per_label", fixed=0.5, grid=threshold_grid([0.05, 0.95, 0.05]), min_pos=5)
    g = pick_thresholds(p, y, mode="global", fixed=0.5, grid=threshold_grid([0.05, 0.95, 0.05]), min_pos=5)
    assert t[6] == g[6]

def test_cross_fit_uses_only_other_folds():
    rng = np.random.default_rng(2); p = rng.random((30, 7)); y = p > 0.5; folds = np.repeat([0, 1, 2], 10)
    kw = dict(mode="global", fixed=0.5, grid=threshold_grid([0.05, 0.95, 0.05]), min_pos=1)
    _, per_fold = cross_fit(p, y, folds, **kw)
    assert per_fold[0] == list(pick_thresholds(p[folds != 0], y[folds != 0], **kw))

def test_bootstrap_deterministic_and_paired_zero():
    rng = np.random.default_rng(3); y = rng.random((40, 7)) > 0.6; pr = rng.random((40, 7)) > 0.6; g = [str(i // 2) for i in range(40)]
    a = bootstrap(y, pr, g, n=300, seed=13, ci=0.95, pred_b=pr)
    assert a == bootstrap(y, pr, g, n=300, seed=13, ci=0.95, pred_b=pr)
    assert a["ci"][0] <= a["macro_f1"] <= a["ci"][1] and a["diff"] == 0 and a["diff_ci"] == [0.0, 0.0]
```

- [ ] **Step 2: Run** `.venv/bin/python -m pytest tests/test_qexp_metrics.py -v`. Expected: FAIL with an import error.
- [ ] **Step 3: Implement.**
  - Use `sklearn.metrics.precision_recall_fscore_support(..., zero_division=0)`.
  - `threshold_grid` uses `np.round(np.linspace(start, stop, round((stop - start) / step) + 1), 10)`, because `np.arange` yields 0.15000000000000002.
  - The global mode maximizes macro-F1. Per-label mode maximizes each label's F1. Break ties by taking the grid value closest to 0.5.
  - The bootstrap resamples whole groups with `np.random.default_rng(seed)` and reports percentile intervals at `(1-ci)/2` and `(1+ci)/2`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat(qexp): metrics, cross-fitted thresholds, grouped paired bootstrap"`

### Task 3: Model families behind one interface

**Files:** Create `model/qexp/models.py`, `model/tests/test_qexp_models.py`

**Interfaces:**
- Consumes: `qcnn.tokenize.normalize`, `qcnn.tokenize.tokenize`, `qcnn.model.load_ckpt`, `qcnn.tokenize.Vocab`, `qcnn.export.predict`.
- Produces:
  - The `Model` protocol: `fit(texts: list[str], y: np.ndarray) -> Model`, `predict_proba(texts: list[str]) -> np.ndarray[N×7]`, `save(dir: Path) -> list[Path]`.
  - `build(config: dict) -> Model` (the config is complete and merged).
  - `load_model(dir: Path) -> Model`, which reads `model.json` = `{"family", "config"}`.
  - `FAMILIES: dict[str, type]`, holding `"tfidf_lr"` and `"cnn_ckpt"`; Task 8 adds more.
  - `ConfigError(ValueError)`.

- [ ] **Step 1: Write the failing tests.** The `cnn_ckpt` fixture saves a tiny `TextCNN` exactly as `tests/test_finetune.py::ckpt` does.

```python
EMPTY = ["", "   ", "🙂🙂"]
TF = {"family": "tfidf_lr", "tokenizer": "qcnn", "features": "word+char", "word_ngram": [1, 2], "char_ngram": [2, 5],
      "sublinear_tf": True, "min_df": 1, "C": 10.0, "class_weight": "none", "estimator": "logreg", "max_iter": 2000}

@pytest.mark.parametrize("features", ["word", "char", "word+char"])
def test_tfidf_shape_and_empty_rows(features):
    m = build({**TF, "features": features}).fit(*seed_xy())
    p = m.predict_proba(seed_xy()[0][:5] + EMPTY)
    assert p.shape == (8, 7) and ((0 <= p) & (p <= 1)).all() and (p[5:] == 0).all()

def test_qcnn_tokenizer_folds_curly_apostrophe():
    m = build(TF).fit(*seed_xy()); a, b = m.predict_proba(["I’m fine", "I'm fine"]); assert np.array_equal(a, b)

def test_tfidf_deterministic_and_roundtrip(tmp_path):
    x, y = seed_xy(); p1 = build(TF).fit(x, y).predict_proba(x); m = build(TF).fit(x, y); m.save(tmp_path)
    assert np.array_equal(p1, m.predict_proba(x)) and np.array_equal(p1, load_model(tmp_path).predict_proba(x))

def test_cnn_ckpt_matches_qcnn_predict_and_zeros(cnn_ckpt):
    m = build({"family": "cnn_ckpt", "checkpoint": str(cnn_ckpt), "checkpoint_sha256": sha256_file(cnn_ckpt)}).fit([], np.zeros((0, 7)))
    net, ck = load_ckpt(cnn_ckpt); v = Vocab.load(ck["vocab_path"])
    assert np.allclose(m.predict_proba(["so tired"])[0], predict(net, v, "so tired")) and (m.predict_proba(EMPTY) == 0).all()

def test_cnn_ckpt_rejects_wrong_sha(cnn_ckpt):
    with pytest.raises(ConfigError, match="sha256"):
        build({"family": "cnn_ckpt", "checkpoint": str(cnn_ckpt), "checkpoint_sha256": "0" * 64})

@pytest.mark.parametrize("bad", [{"family": "nope"}, {**TF, "features": "both"}, {**TF, "C": -1.0}, {k: v for k, v in TF.items() if k != "C"}])
def test_bad_config_rejected(bad):
    with pytest.raises(ConfigError):
        build(bad)
```

`seed_xy()` loads `tests/fixtures/umich_emotion_seed.csv` train rows with `qcnn.data.load_emotion_seed` and returns `(texts, np.array(y) > 0.5)`.

- [ ] **Step 2: Run.** Expected: FAIL with an import error.
- [ ] **Step 3: Implement.**
  - `tfidf_lr`: a `FeatureUnion` of word and/or char `TfidfVectorizer` feeding `OneVsRestClassifier`.
    - `tokenizer="qcnn"` sets the word vectorizer to `tokenizer=qcnn.tokenize.tokenize, token_pattern=None, lowercase=False`, and the char vectorizer to `analyzer="char_wb", preprocessor=qcnn.tokenize.normalize, lowercase=False`.
    - `tokenizer="sklearn"` uses sklearn's defaults, to match the historical baseline.
    - The estimator is `"logreg"` (`LogisticRegression(C, class_weight, max_iter)`) or `"linear_svc"` (`CalibratedClassifierCV(LinearSVC(C, class_weight, random_state=seed))`). The plan reviewer measured an 8e-7 drift between two `linear_svc` fits without a fixed `random_state`. `build` takes the seed from the merged config's `seed` key, which `merge_config` copies from `protocol.seed`.
  - `cnn_ckpt`: `fit` is a no-op, and prediction uses `qcnn.export.predict` per text.
  - Every family applies the no-token rule once in a shared helper.
  - Validation checks required keys, allowed values and positive `C`.
  - Save uses `joblib.dump` plus `model.json`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat(qexp): tfidf_lr and cnn_ckpt families"`

### Task 4: Reproduce the baseline (milestone 1)

**Files:** Create `model/qexp/reproduce.py`, `model/tests/test_qexp_reproduce.py`, `model/experiments/runs/baseline/reproduce.json` (output), `model/experiments/runs/baseline/DISCREPANCY.md` (written by a human after Step 6)

**Interfaces:**
- Consumes: `load_protocol`, `resolve`, `sha256_file`, `provenance`, `build`, `score`, `qcnn.train.main`, `qcnn.finetune.main`, `qcnn.data.load_emotion_seed`.
- Produces:
  - `compare(measured: float, historical: float, decimals: int) -> dict` with keys `measured, historical, delta, match`.
  - `reproduce(protocol: dict, retrain: bool) -> dict`, written to `<runs_dir>/baseline/reproduce.json` with keys `provenance, inputs{path: sha256}, commands, cnn, cnn_retrained?, tfidf`.
  - `reproduce_gate(protocol) -> None`, which raises unless `reproduce.json` exists and every `match` is true or `DISCREPANCY.md` exists.

- [ ] **Step 1: Write the failing tests:**

```python
def test_compare_rounds_to_declared_decimals():
    assert compare(0.48842, 0.488, 3)["match"] and not compare(0.4889, 0.488, 3)["match"]
    assert compare(0.687, 0.685, 3)["delta"] == pytest.approx(0.002)

def test_reproduce_record_and_gate(fixture_protocol):  # conftest: tiny TextCNN at checkpoints/emotion_ft.pt, its sha in reproduce.checkpoint_sha256
    rec = reproduce(fixture_protocol, retrain=False)
    assert {"provenance", "inputs", "commands", "cnn", "tfidf"} <= rec.keys()
    assert rec["inputs"][str(resolve(fixture_protocol, fixture_protocol["data"]["benchmark_csv"]))]
    with pytest.raises(RuntimeError, match="DISCREPANCY"):
        reproduce_gate(fixture_protocol)   # fixture numbers never match 0.488/0.685
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** First extend `conftest.py`: `fixture_protocol` also saves a tiny `TextCNN` and vocab (the same way as `test_finetune.py::ckpt`) to `tmp_path/checkpoints/emotion_ft.pt` and sets `reproduce.checkpoint_sha256` to its hash.
  - Always verify `reproduce.checkpoint_sha256`. Verify `[external_sha256]` only with `--retrain`, which is the only path that reads `.cache`. On a mismatch or a missing hash, raise `RuntimeError` naming the file.
  - Score the checkpoint on the benchmark at `cutoff_cnn`.
  - Fit `reproduce.tfidf` on the seed rows in `train_splits`, then score it at its fixed threshold.
  - With `--retrain`, every output path is spelled out under `retrain_dir`. `finetune`'s defaults would otherwise overwrite `checkpoints/emotion_ft.pt` and the tracked `export/metrics.json`.
    - First run `qcnn.train.main(["--task","emotion","--device","cpu","--out",R,"--metrics",R/"metrics.json"])`.
    - Then run `qcnn.finetune.main(["--ckpt-in",R/"emotion.pt","--seed",seed_csv,"--ckpt-out",R/"emotion_ft.pt","--metrics",R/"metrics.json","--device","cpu"])`, where `R = resolve(retrain_dir)`.
    - Score the result as `cnn_retrained`, including its `checkpoint_sha256`, and record both argv lists in `commands`.
  - `reproduce_gate` also requires `cnn_retrained` to be present, so trials cannot start before the background retrain finishes.
  - Add `test_retrain_writes_only_under_retrain_dir`: monkeypatch `qcnn.train.main` and `qcnn.finetune.main` to record their argv, then assert every path argument after `--out`, `--metrics` and `--ckpt-out` is under `retrain_dir`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat(qexp): baseline reproduction with hashes and gate"`
- [ ] **Step 6: Run it on the real data.** Run `.venv/bin/python -m qexp.reproduce`. Expected: `cnn.measured` 0.48842, `match: true`; `tfidf.measured` ≈ 0.687, `match: false`. Then run `.venv/bin/python -m qexp.reproduce --retrain` in the background; CPU training takes tens of minutes. Record its number, which is expected near 0.489 but unverified from a clean base.
- [ ] **Step 7: Write `DISCREPANCY.md`** (human-reviewed). It must contain:
  - the three configurations within 0.003 of 0.685 (from the evidence section);
  - the statement that the historical TF-IDF configuration is unrecoverable and that `reproduce.tfidf` is the declared baseline from now on;
  - the CNN retrain delta and its cause (device and nondeterminism).

  Commit `experiments/runs/baseline/` with `git commit -m "exp: baseline reproduction record"`.

### Task 5: Holdout tooling and collection protocol (start the human track here)

**Files:** Create `model/qexp/holdout.py`, `model/tests/test_qexp_holdout.py`, `model/experiments/HOLDOUT_PROTOCOL.md`

**Interfaces:**
- Holdout directory (outside the repo), with three files:
  - `examples.csv`: `response_id, participant_id, scenario_id, text`
  - `annotations.csv`: `response_id, annotator, labels` (`;`-joined)
  - `gold.csv`: `response_id, labels`
- Produces:
  - `validate(dir: Path) -> None`, which raises `ValueError` listing every problem.
  - `agreement(dir: Path) -> dict`: `{"per_label": {label: {"kappa", "percent_agreement", "prevalence_a", "prevalence_b"}}, "macro_f1_a_vs_b": float}`. The macro-F1 treats one annotator's labels as predictions for the other's (it is symmetric). This is the human ceiling the production gate uses.
  - `freeze(dir: Path, protocol: dict) -> dict`, which writes the file at `protocol["holdout"]["lock"]` with keys `examples_sha256, gold_sha256, n, n_participants, support{label}, scoring{metric, ci, bootstrap_resamples, participant_column, seed}` and never any text.
  - `load_holdout(protocol, dir: Path) -> tuple[list[str], np.ndarray, list[str]]`, returning texts, gold and participant groups. It refuses a `dir` inside the repo (`git rev-parse --show-toplevel`).
  - `agreement` also returns `macro_f1_vs_gold: {annotator: float}` when `gold.csv` exists, the same function Task 6 uses for the human-ceiling check.

- [ ] **Step 1: Write the failing tests.** They use a `holdout_dir` fixture with 6 responses from 3 participants and two annotators.
  - `test_validate_rejects_unknown_label`: `"Joy"` raises, with a message naming the row.
  - `test_validate_rejects_one_annotation`.
  - `test_validate_rejects_same_annotator_twice`.
  - `test_validate_rejects_gold_missing_response`.
  - `test_validate_rejects_text_column_in_gold`.
  - `test_agreement_identical_annotators_kappa_one`: every label's `kappa == 1.0` and `macro_f1_a_vs_b == 1.0`.
  - `test_freeze_lock_has_hashes_support_and_no_text`: the lock's JSON contains no example text as a substring, and `support` sums equal the gold label count.
  - `test_load_refuses_dir_inside_repo`: `ValueError` mentioning `outside the repo`.
  - `test_agreement_vs_gold`: annotator A matching gold exactly gives `macro_f1_vs_gold["A"] == 1.0`.
  - `test_load_refuses_changed_gold`: edit gold after freeze, and a `RuntimeError` mentions `gold_sha256`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Labels are checked against `LABELS`, the same rule as `qcnn.data.load_emotion_seed`.
  - Kappa uses `sklearn.metrics.cohen_kappa_score` on the per-label binary vectors.
  - `freeze` prints a warning line for each label whose support is below `holdout.min_support_per_label`.
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Write `HOLDOUT_PROTOCOL.md`.** It is a checklist and covers:
  - an IRB determination from U-M before any collection, plus consent text stating the purpose and that no answer affects services;
  - deidentification: remove names, uniqnames, emails, phone numbers and specific identifying details before labeling;
  - storage only where the IRB determination allows, never in this repo, never in the agent's workspace, and never pasted into an LLM;
  - a crisis-disclosure path: any response suggesting risk goes to the CAPS escalation contact named in `reports/UMich wellbeing quiz safety brief.md`, and is excluded from the holdout;
  - two annotators labeling independently from `data/ANNOTATION_GUIDE.md` without seeing model predictions, adjudication by a third person into `gold.csv`, and `python -m qexp.holdout agreement` with kappa recorded in `experiments/holdout_agreement.json` (numbers only);
  - a composition quota: at least `min_support_per_label` positives per emotion, plus short (≤ 5 words), indirect, mixed-emotion and ordinary neutral answers, every row carrying `participant_id` and `scenario_id`;
  - a sizing note: the production gate needs a 95% CI lower bound ≥ 0.65 around a score near 0.70, so plan on several hundred responses, since 140 rows give about ±0.07;
  - running `python -m qexp.holdout freeze` before Task 9 evaluates anything.
- [ ] **Step 6: Commit:** `git commit -m "feat(qexp): holdout validation, agreement, freeze; collection protocol"`

### Task 6: Data audit, manifest, groups, annotation guide

**Files:** Create `model/qexp/audit.py`, `model/tests/test_qexp_audit.py`, `model/data/ANNOTATION_GUIDE.md`, `model/data/ambiguous.csv` (header only, filled by humans). The CLI outputs `model/data/MANIFEST.json` and `groups.csv`; with `--review-out DIR` (outside the repo) it also writes the review sample there. `--all-dev-and-benchmark` writes every dev and benchmark row instead of a sample.

**Interfaces:**
- Produces:
  - `near_duplicate_pairs(texts: list[str], threshold: float) -> list[tuple[int, int, float]]`, using char_wb (3, 5) TF-IDF cosine over `qcnn.tokenize.normalize`.
  - `union_groups(n: int, pairs) -> list[int]`.
  - `row_id(text: str) -> str`, the first 16 hex characters of sha256 of `normalize(text)`.
  - `build_manifest(protocol) -> dict`, with keys `data_version, files{path:{sha256, splits{split:{n, multi_label, labels{label:n}}}}}, exact_duplicates, near_duplicates, top_ngrams{file:[[ngram, df]]}`.
  - `data_version(manifest) -> str`.
  - CLI `python -m qexp.audit`.
  - `groups.csv` has columns `row_id, file, split, group`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_near_duplicates_grouped():
    t = ["I miss home a lot", "i miss home a lot!", "the exam went great"]
    pairs = near_duplicate_pairs(t, 0.6)
    assert [(a, b) for a, b, _ in pairs] == [(0, 1)]
    g = union_groups(3, pairs); assert g[0] == g[1] != g[2]

def test_manifest_counts_fixture(fixture_protocol):
    m = build_manifest(fixture_protocol); seed = m["files"][str(resolve(fixture_protocol, fixture_protocol["data"]["seed_csv"]))]
    rows = list(csv.DictReader(open(resolve(fixture_protocol, fixture_protocol["data"]["seed_csv"]))))
    assert seed["splits"]["train"]["n"] == sum(r["split"] == "train" for r in rows)
    assert len(m["data_version"]) == 12

def test_row_id_ignores_curly_apostrophe_and_case():
    assert row_id("I’m OK") == row_id("i'm ok")
```

- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - `data_version` is the first 12 hex characters of sha256 over the sorted `path:sha256` lines.
  - The review sample is written only with `--review-out DIR`, and refused when `DIR` is inside the repo. It contains benchmark text, which must never sit in the loop agent's tree. It is stratified: `audit.review_per_label` rows per label from the dev and benchmark files, with `random.Random(seed)`, in the holdout layout (`examples.csv`, plus `gold.csv` holding the current labels) so `qexp.holdout agreement` can read it.
  - `top_ngrams` covers only the seed and dev files, never the benchmark.
  - Add `test_review_out_inside_repo_refused` and `test_manifest_has_no_benchmark_ngrams`.
  - Leave this comment in the code: `# shortcut: char TF-IDF cosine finds lexical paraphrases only; add encoder cosine if Task 8 is installed and audits miss semantic paraphrases`.
- [ ] **Step 4: Run.** Expected: PASS. Then run `.venv/bin/python -m qexp.audit`. Expected counts:
  - seed: train 504, dev 6, test 4;
  - dev file: 120 rows, 8 multi-label;
  - benchmark: 140 rows, 14 multi-label;
  - no exact duplicates;
  - at least one near-duplicate pair between the benchmark and dev (the "Maize and Blue Cupboard" rows, cosine ≈ 0.71).
- [ ] **Step 5: Draft `ANNOTATION_GUIDE.md`** for owner sign-off.
  - Proposed rules:
    - label the feeling the writer expresses or clearly implies about themselves, not the valence of the event (a surprising event with no felt surprise is not `surprise`);
    - multi-label is allowed when two feelings are each expressed;
    - `neutral` is exclusive and is used only when no emotion is expressed or implied, matching the current data, where `neutral` never co-occurs.
  - For each label: a definition, include/exclude rules, and two examples quoted from the seed or dev files, never the benchmark.
  - End with a sign-off block: `approved_by`, `date`, `data_version`.
  - `ambiguous.csv` has columns `row_id, file, issue, current_labels, proposed_labels, decision, decided_by`. Humans fill it from the review sample outside the repo, using `row_id`s, not text.
  - Relabeling applies only after sign-off. It changes `data_version`, so the next trials must use a new `runs_dir`.
- [ ] **Step 6: Human ceiling check (no IRB needed; the data is synthetic).**
  - Run `.venv/bin/python -m qexp.audit --review-out <dir outside repo> --all-dev-and-benchmark`, which writes all 260 dev and benchmark rows in the holdout layout.
  - Two people label every row blind from `ANNOTATION_GUIDE.md`, into `annotations.csv`.
  - Run `.venv/bin/python -m qexp.holdout agreement <dir>` and copy the numbers (no text) to `experiments/synthetic_agreement.json`.
  - If either annotator's `macro_f1_vs_gold` is below `search.target` (0.85), the target is out of reach on these labels. Record that in the ledger, and the owner revisits the target or the labels before Task 10 freezes the protocol.
- [ ] **Step 7: Commit:** `git commit -m "feat(qexp): data audit, manifest, groups; annotation guide draft"`

### Task 7: Dev protocol, trial runner, loop policy, freeze checks

**Files:** Create `model/qexp/data.py`, `model/qexp/trials.py`, `model/qexp/loop.py`, `model/experiments/trials.toml`, `model/tests/test_qexp_trials.py`, `model/tests/test_qexp_loop.py`. Modify `model/qexp/protocol.py` (add `check_frozen`), `model/tests/test_qexp_protocol.py`, `model/experiments/protocol.toml` (add `[freeze]`), and `model/tests/conftest.py`. The conftest gets a new `gated_protocol` fixture; `fixture_protocol` stays unchanged, so Task 4's gate test still fails as intended. `gated_protocol`:
1. Builds on `fixture_protocol`.
2. Runs `audit.main` into `tmp_path/data/`.
3. Writes a `reproduce.json` (with `cnn_retrained`) and `DISCREPANCY.md` under `tmp_path/<runs_dir>/baseline/`.
4. Runs `git init`, commits `tmp_path`, and creates the freeze tag.

**Interfaces:**
- Consumes: Tasks 1–4 and 6.
- Produces:
  - `protocol.check_frozen(protocol) -> None`. It raises `RuntimeError` listing every violation, in four cases:
    - the tag in `freeze.tag` is missing;
    - any `freeze.frozen` path differs from the tag (`git diff --quiet <tag> -- <path>`, which compares the working tree with the tag);
    - any `freeze.append_only` path shows deleted lines (`git diff --numstat <tag> -- <path>`; a `-` count from a binary file also counts as a violation);
    - …except files listed in `freeze.regenerated`.
  - `data.Pool` (dataclass: `texts, y, source, row_id, group`).
  - `data.load_pool(protocol, cfg) -> Pool`:
    - Seed rows are included when `cfg["use_seed"]`; dev rows are always included.
    - `goemotions_n` rows are sampled with `random.Random(seed)` from `qcnn.data.load_goemotions(.cache, "train")`, after verifying `[external_sha256]` for the GoEmotions files.
    - Each `augment` file is read from `data.augment_dir`. A file is rejected (`ValueError`) when it has no sibling `<name>.prompt.md`, or when any row is at or above `near_dup_cosine` to a dev or benchmark row.
    - Any training row at or above `near_dup_cosine` to a benchmark row is dropped from the pool, and its `row_id` is returned in `Pool.excluded`.
  - `data.assign_folds(pool, k, seed) -> np.ndarray[int]`. Dev rows get `GroupKFold(k, shuffle=True, random_state=seed)` over their groups. A non-dev row in a dev row's group gets that fold. Every other row gets −1 (always training).
  - `data.check_data_unchanged(protocol) -> str`, which returns `data_version` or raises.
  - `trials.load_trials(path) -> list[dict]` (each with `batch, category, hypothesis`).
  - `trials.merge_config(trial, protocol) -> dict`, merging `defaults.all`, then `defaults.<family>`, then the trial.
  - `trials.config_hash(cfg) -> str`.
  - `trials.run_trial(cfg, protocol, out_dir) -> dict`.
  - CLI `python -m qexp.trials validate | run-batch | report | errors TRIAL_ID`.
  - `loop.decide(state: dict, search: dict) -> str`, returning one of `propose, confirm, switch_category, stop_confirmed, stop_budget, stop_exhausted`.
  - `loop.status(protocol) -> dict`, with keys `next_action, next_category, confirm_trial, trials_used, max_trials, best_trial, best_dev, confirmations_used, plateaued, batches`.
- Trial record `<runs_dir>/<id>/`:
  - `config.json`: the merged config, `config_hash`, `data_version`, provenance, augment file hashes, `excluded` row ids.
  - `oof_predictions.csv`: `row_id, fold, gold_<label>…, prob_<label>…, pred_<label>…` for dev rows, with no text.
  - `thresholds.json`: `final` (picked on all OOF rows) and `per_fold`.
  - `metrics.json`: `status, macro_f1, per_label, exact_match, mean_labels_per_row, fold_macro_f1, dev_ci, seconds`. It is written last and atomically (temp file plus `os.replace`). A run dir without `metrics.json` is incomplete.
  - `error.log` on failure.
- `state` passed to `decide`: `{"baseline_dev": float | None, "trials": [{"id", "batch", "category", "macro_f1": float | None}], "confirmations": [{"trial_id", "passed"}]}`. `macro_f1` is None for failed trials. `trials_used == len(trials)`.

- [ ] **Step 1: Add `[freeze]` to the protocol and write the failing freeze tests.**

```toml
[freeze]
tag = "exp-freeze-1"
frozen = ["experiments/protocol.toml", "experiments/AGENT.md", "experiments/loop-settings.json", "qexp", "qcnn",
          "data/umich_emotion_seed.csv", "data/umich_emotion_dev.csv", "data/umich_emotion_eval.csv",
          "data/MANIFEST.json", "data/groups.csv", "experiments/runs/baseline"]
append_only = ["experiments/trials.toml", "experiments/runs", "data/augment", "experiments/frozen"]
regenerated = ["experiments/runs/LEADERBOARD.md"]
```

  Tests in `test_qexp_protocol.py`, using `gated_protocol`:
  - `test_check_frozen_passes_on_tag`.
  - `test_check_frozen_rejects_committed_protocol_edit`: commit a changed `search.target`, and the error names `experiments/protocol.toml`.
  - `test_check_frozen_rejects_deleted_run_file`: commit the deletion of a run's `metrics.json`.
  - `test_check_frozen_rejects_rewritten_confirmation`: replace a line in `confirmations.jsonl`.
  - `test_check_frozen_allows_appends`: append a batch to `trials.toml` and a line to `confirmations.jsonl`.
  - `test_check_frozen_requires_tag`.

- [ ] **Step 2: Write the failing loop-policy tests.** `S` is the repo protocol's `search` table, whose `categories` are `["linear", "data", "encoder", "ensemble"]`.

```python
T = lambda tid, b, c, v: {"id": tid, "batch": b, "category": c, "macro_f1": v}
def st(trials, conf=(), base=0.70): return {"baseline_dev": base, "trials": trials, "confirmations": list(conf)}
def flat(cat, b0, v=.70): return [T(f"{cat}{b}", b, cat, v) for b in range(b0, b0 + S["patience_batches"])]

def test_propose_at_start():            assert decide(st([]), S) == "propose"
def test_confirm_at_target_inclusive(): assert decide(st([T("t1", 1, "linear", 0.85)]), S) == "confirm"
def test_switch_after_three_flat_batches():
    tr = [T("a", 1, "linear", .72), T("b", 2, "linear", .722), T("c", 3, "linear", .724), T("d", 4, "linear", .726)]
    assert decide(st(tr), S) == "switch_category"
def test_gain_resets_patience():
    tr = [T("a", 1, "linear", .72), T("b", 2, "linear", .722), T("c", 3, "linear", .73), T("d", 4, "linear", .731)]
    assert decide(st(tr), S) == "propose"
def test_exhausted_only_when_every_category_plateaued():
    tr = [t for i, c in enumerate(S["categories"]) for t in flat(c, 1 + 3 * i)]
    assert decide(st(tr), S) == "stop_exhausted"
    assert decide(st(tr[:-1]), S) == "propose"          # last category has only 2 flat batches
def test_unplateaued_earlier_category_prevents_exhaustion():
    tr = [T("l1", 1, "linear", .72)] + [t for i, c in enumerate(S["categories"][1:]) for t in flat(c, 2 + 3 * i, .72)]
    assert decide(st(tr), S) == "switch_category"       # linear has 1 batch, not plateaued
def test_budget():
    assert decide(st([T(f"t{i}", i, "linear", .72) for i in range(S["max_trials"])]), S) == "stop_budget"
def test_confirmed():
    assert decide(st([T("t9", 1, "linear", .96)], conf=[{"trial_id": "t9", "passed": True}]), S) == "stop_confirmed"
def test_failed_confirmation_moves_to_next_candidate():
    tr = [T("t9", 1, "linear", .96), T("t10", 2, "linear", .86)]
    assert decide(st(tr, conf=[{"trial_id": "t9", "passed": False}]), S) == "confirm"
def test_confirmations_used_up():
    c = [{"trial_id": f"x{i}", "passed": False} for i in range(S["max_confirmations"])]
    assert decide(st([T("t10", 1, "linear", .90)], conf=c), S) == "stop_budget"
```

Rules `decide` must implement, checked in this order:
1. `stop_confirmed` if any confirmation passed.
2. **Candidates** are trials with `macro_f1 >= target` and no confirmation, passed or failed. If any exist: return `confirm` while confirmations used < `max_confirmations` (`status()` puts the highest-scoring candidate in `confirm_trial`); otherwise return `stop_budget`.
3. `stop_budget` if `trials_used >= max_trials`.
4. If the last batch's category has plateaued: return `switch_category` when any category in `search.categories` has not plateaued (`next_category` is the first one with no batches, else the first one not plateaued); otherwise return `stop_exhausted`.
5. Otherwise `propose`.

Definitions:
- **Running best:** the best `macro_f1` among ok trials whose confirmation did not fail. It starts at `baseline_dev`; `None` counts as −∞.
- **Gain:** a batch's gain is the running best after it minus the running best before it.
- **Plateau:** a category has plateaued when it has at least `patience_batches` batches and its last `patience_batches` batches each gained less than `min_gain`.
- **Next category:** `validate` rejects a new batch whose category has plateaued or is not in `search.categories`.

- [ ] **Step 3: Write the failing runner tests** (`gated_protocol`, tiny TF-IDF configs):
  - `test_folds_keep_groups_together`: every group's dev rows share one fold, and a seed row grouped with a dev row gets that fold.
  - `test_folds_deterministic`.
  - `test_run_trial_writes_all_records`: all four files exist, `metrics.json` has the keys listed above, and `status == "ok"`.
  - `test_failed_trial_keeps_error_log_and_counts`: config `C = -1.0` gives `status == "failed"`, `error.log` contains `ConfigError`, and `status()["trials_used"]` includes it.
  - `test_rerun_identical_oof`, parametrized over `estimator` in `["logreg", "linear_svc"]`: running the same config twice in two dirs gives identical `oof_predictions.csv` bytes.
  - `test_config_edited_after_run_rejected`: `validate` raises, mentioning `t01`.
  - `test_validate_rejects_plateaued_category`.
  - `test_run_batch_refuses_dirty_tree`: monkeypatch `require_clean` to raise, and assert no run dir is created.
  - `test_run_batch_refuses_when_frozen_check_fails`.
  - `test_run_batch_refuses_without_reproduce_gate`.
  - `test_run_batch_refuses_while_locked`: an existing `<runs_dir>/.lock` makes it raise, with a message telling a human to delete the lock if no batch is running.
  - `test_incomplete_run_dir_is_rerun`: a trial dir without `metrics.json` is removed and the trial runs again.
  - `test_augment_copy_of_benchmark_rejected`: an augment file holding a benchmark sentence gives `ValueError` mentioning `near-duplicate`.
  - `test_augment_without_prompt_file_rejected`.
  - `test_training_row_near_benchmark_is_excluded`: a dev row copied from a benchmark row is absent from the pool and listed in `excluded`.
  - `test_batch_larger_than_batch_size_rejected`.
- [ ] **Step 4: Run** `.venv/bin/python -m pytest tests/test_qexp_protocol.py tests/test_qexp_trials.py tests/test_qexp_loop.py -v`. Expected: FAIL.
- [ ] **Step 5: Implement.**
  - `run_trial`:
    1. Load the pool and assign folds.
    2. For each fold, `build(cfg).fit` on rows whose fold differs from it, including the −1 rows, then predict that fold's dev rows.
    3. `cross_fit` the thresholds.
    4. `score` the result.
    5. `bootstrap` the dev CI with groups.
    6. Pick final thresholds on all OOF rows.
  - Wrap everything in try/except and write `traceback.format_exc()` to `error.log`.
  - `run-batch` gates in this order:
    1. `check_frozen`.
    2. `require_clean([protocol, trials, data/, qexp/])`.
    3. `reproduce_gate`.
    4. `check_data_unchanged`.
    5. `validate`.
    6. Take the lock with `os.open(<runs_dir>/.lock, O_CREAT | O_EXCL)` and release it in `finally`.

    It then runs the first batch with unrun or incomplete trials, refusing if `trials_used + len(batch) > max_trials`.
  - `report` writes `<runs_dir>/LEADERBOARD.md` (ranked by `macro_f1`, with `dev_ci`, per-label F1 and category) and prints `status()` as JSON.
  - `errors` writes `<runs_dir>/<id>/errors.csv`: dev text, gold, predicted labels and probabilities, sorted by the number of wrong label decisions.
  - On the current data almost every dev row is its own group (only 3 near-duplicate pairs in 774 rows). The grouping still matters for augment files and the holdout, and seed template rows are never scored, so templates cannot straddle folds.
- [ ] **Step 6: Run.** Expected: PASS. Then run `.venv/bin/python -m pytest -q`; everything should pass, including Task 4's gate test.
- [ ] **Step 7: Write `experiments/trials.toml` with batch 1 only.** Batches 2+ come from the loop. `t02`'s `checkpoint_sha256` is copied from `reproduce.json["cnn_retrained"]["checkpoint_sha256"]`.

```toml
[[batch]]
id = 1
category = "linear"
hypothesis = "Baselines under the dev protocol, and global vs per-emotion thresholds on the declared TF-IDF baseline."
[[batch.trial]]
id = "t01"   # reproduce.tfidf's model and cutoff, trained under the dev protocol (seed + dev folds)
family = "tfidf_lr"
tokenizer = "sklearn"
threshold_mode = "fixed"
threshold = 0.20
[[batch.trial]]
id = "t02"   # existing CNN (CPU retrain from Task 4), never trained on dev rows
family = "cnn_ckpt"
checkpoint_sha256 = "<from reproduce.json>"
[[batch.trial]]
id = "t03"
family = "tfidf_lr"
tokenizer = "sklearn"
threshold_mode = "global"
[[batch.trial]]
id = "t04"
family = "tfidf_lr"
tokenizer = "sklearn"
threshold_mode = "per_label"
```

- [ ] **Step 8: Commit:** `git commit -m "feat(qexp): dev protocol, trial runner, loop policy, freeze checks; batch 1 declared"`

### Task 8: Encoder and ensemble families

**Files:** Create `model/tests/test_qexp_families.py`. Modify `model/requirements.lock`. Modify `model/qexp/models.py` (register `encoder_lr`, `ensemble`), `model/qexp/trials.py` (resolve ensemble member ids into merged configs) and `model/experiments/protocol.toml` (add `[defaults.encoder_lr]` and `[defaults.ensemble]`, committed before any encoder trial).

**Interfaces:**
- `encoder_lr` config keys: `model, revision, C, class_weight, max_iter, threshold_mode, threshold`. Embeddings come from `SentenceTransformer(model, revision=revision, device="cpu").encode(texts, normalize_embeddings=True)`. They are cached in `experiments/cache/emb-<sha256(model+revision)[:12]>.npz`, keyed by `row_id`. The head is a per-label `LogisticRegression` via `OneVsRestClassifier`. The module-level seam `_embed(texts, model, revision) -> np.ndarray` lets tests stub it.
- `ensemble` config keys: `members: list[str]` (trial ids), `weights: list[float]` (same length, summing to 1), `threshold_mode, threshold`. Each member is fitted with its own merged config, and the probabilities are averaged with the weights.

- [ ] **Step 1: Write the failing tests:**
  - `test_encoder_uses_cache`: stub `_embed` with a call counter; predicting the same texts twice calls it once per unseen text.
  - `test_encoder_empty_rows_zero`.
  - `test_encoder_missing_dependency_message`: monkeypatch the import to fail, and an `ImportError` mentions `requirements.lock`.
  - `test_encoder_rejects_empty_revision`: `ConfigError`.
  - `test_ensemble_is_weighted_mean_of_members`: two TF-IDF members with weights [0.25, 0.75].
  - `test_ensemble_rejects_unknown_member_and_bad_weights`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement** as specified. Import `sentence_transformers` inside `_embed` only.
- [ ] **Step 4: Run.** Expected: PASS without sentence-transformers installed.
- [ ] **Step 5: Install and pin the encoder dependencies.** Run `.venv/bin/pip install -c requirements.lock sentence-transformers` (the existing pins hold), then `.venv/bin/pip freeze > requirements.lock` and run the full test suite. If pip cannot satisfy the constraints, stop and record a ruling; never let it upgrade numpy, scipy, torch or scikit-learn mid-experiment. Get the model revision with `.venv/bin/python -c "from huggingface_hub import model_info; print(model_info('sentence-transformers/all-MiniLM-L6-v2').sha)"` and put it in `[defaults.encoder_lr]` with `C = 1.0, class_weight = "none", max_iter = 2000, threshold_mode = "global", threshold = 0.5`.
- [ ] **Step 6: Commit:** `git commit -m "feat(qexp): encoder_lr and ensemble families"`

### Task 9: Freeze, confirm, final evaluation

**Files:** Create `model/qexp/final.py`, `model/tests/test_qexp_final.py`

**Interfaces:**
- Consumes: `models.build`/`load_model`, `trials.merge_config`, `data.load_pool`, `metrics.*`, `holdout.load_holdout`, `reproduce` helpers.
- Produces:
  - `freeze(trial_id: str, name: str, protocol) -> Path`. It refits on the full pool (all folds) and uses that trial's `thresholds.json["final"]`. It writes `experiments/frozen/<name>/` holding the model files and `FROZEN.json`: `trial_id, config, config_hash, thresholds, labels, preprocessing, data_version, protocol_sha256, git_commit, artifacts{file: sha256}`.
  - `load_frozen(dir) -> tuple[Model, np.ndarray, dict]`, which raises `RuntimeError` on a hash mismatch.
  - `confirm(name, protocol) -> dict`. It scores the benchmark and appends `{name, trial_id, macro_f1, passed, at}` to `<runs_dir>/confirmations.jsonl`. It refuses once `max_confirmations` is used and returns only the macro-F1 and pass/fail.
  - `evaluate(candidate: str, baselines: list[str], protocol, holdout: Path | None = None) -> dict`:
    - It uses the holdout only when `holdout` is passed (`--holdout DIR` on the CLI); otherwise it uses the benchmark with `evidence = "synthetic"`.
    - The synthetic report also records `confirmations_used` and `first_confirmation` (that candidate's first benchmark score). Any later benchmark score is post-selection, and the report says so.
    - It writes `experiments/final/<evidence>-report.json` once and refuses if that file exists.
    - The report has keys `evidence, n, macro_f1, ci, per_label{f1, support, precision, recall}, exact_match, mean_labels_per_row, baselines{name: {same keys}}, paired{name: {diff, diff_ci}}, decision`.
    - Baselines are `["baseline", "shipped"]`: the frozen TF-IDF `t01` (spec) and the frozen CNN `t02` (production gate).
    - Groups are `participant_id` for the holdout and `row_id` for the benchmark.
  - `decision_text(report, target) -> str`, which implements the spec's outcome table.
  - CLI `python -m qexp.final freeze TRIAL NAME | confirm NAME | evaluate CANDIDATE BASELINE... | scores NAME TEXTS_JSON OUT_JSON | gate` (`gate` is added in Task 11). `scores` reads `{scenarioId: q1Text}` and writes `{scenarioId: {label: prob}}`. The no-token rule applies.

- [ ] **Step 1: Write the failing tests:**
  - `test_freeze_records_everything`: `FROZEN.json["labels"] == LABELS`, 7 thresholds, and the artifact hashes match the files.
  - `test_load_frozen_detects_tampering`: overwrite one artifact byte, and a `RuntimeError` names the file.
  - `test_confirm_appends_and_caps`: after `max_confirmations` calls, the next one raises.
  - `test_evaluate_synthetic_without_holdout`: `evidence == "synthetic"`, and the decision contains "Performance on real student responses remains unverified".
  - `test_evaluate_runs_once`.
  - `test_evaluate_ignores_environment`: setting any environment variable never switches the evidence to independent; only `holdout=` does.
  - `test_synthetic_report_records_confirmations`.
  - `test_decision_flags_interval_below_target`: `decision_text({"macro_f1": 0.87, "ci": [0.80, 0.92], "evidence": "independent"}, 0.85)` contains "interval extends below 0.85".
  - `test_decision_below_target_says_inspect_errors`.
- [ ] **Step 2: Run.** Expected: FAIL.
- [ ] **Step 3: Implement.** `decision_text` wording follows the spec table:
  - independent and ≥ target: report the score, CI and per-label results, and add "interval extends below <target>" when `ci[0] < target`;
  - synthetic: the synthetic sentence;
  - below target: "Below target: inspect dominant errors (`qexp.trials errors`) and decide between better labels, different training examples, or a different model."
- [ ] **Step 4: Run.** Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat(qexp): freeze, capped confirmation, one-shot final evaluation"`

### Task 10: The agent loop playbook, locked-down session, and batch 1

**Files:** Create `model/experiments/AGENT.md`, `model/experiments/loop-settings.json`, `model/experiments/runs/LEADERBOARD.md` (generated)

- [ ] **Step 1: Write `AGENT.md`.** It is the complete instruction set for one iteration:
  1. Run `.venv/bin/python -m qexp.loop status`, and act on `next_action`.
  2. **`propose` / `switch_category`:**
     - Read `LEADERBOARD.md` and run `qexp.trials errors <best_trial>`.
     - Write one `[[batch]]` (≤ `batch_size` trials) with `category` and a one-sentence `hypothesis` drawn from the errors.
     - On `switch_category`, use `next_category` from the status.
     - Run `qexp.trials validate`, then commit `exp: batch N (<category>) — <hypothesis>`.
     - Run `qexp.trials run-batch` and `qexp.trials report`, then commit `exp: batch N results`.
  3. **`confirm`:** run `qexp.final freeze <confirm_trial> cand-<confirm_trial>`, then `qexp.final confirm cand-<confirm_trial>`, then commit.
  4. **`stop_*`:**
     - Freeze the best trial if it isn't frozen yet, freeze `t01` as `baseline`, and freeze `t02` as `shipped`.
     - Run `qexp.final evaluate cand-<id> baseline shipped`. This always writes the synthetic report; the independent one needs `--holdout`, which only a human passes.
     - Write `experiments/runs/STOP.md`: the stop reason, the best dev score with CI, the confirmation results, the top 3 error patterns, and a recommendation (labels, data or model).
     - Commit, then stop the loop.
  5. **Idea menu by category** (one change at a time from the current best unless the hypothesis says otherwise):
     - **linear:** tokenizer sklearn→qcnn (the qcnn tokenizer matches the browser's, which a future JS port needs), features word/char/word+char, n-gram ranges, `C` ∈ {0.3, 1, 3, 10, 30, 100}, `class_weight`, `estimator` logreg/linear_svc, threshold mode.
     - **data:** `use_seed=false`; `goemotions_n` ∈ {2000, 10000}; new training rows in `data/augment/<name>.csv` (header `text,labels,split`, split `train`).
       - Augment rows are written **blind**, by a subagent dispatched with only `data/ANNOTATION_GUIDE.md`'s text, the target labels, a style description (length, directness), a row count, and an instruction to use no tools.
       - Save that exact prompt as `data/augment/<name>.prompt.md`.
       - Never paste or paraphrase dev text from `errors.csv` into the prompt.
       - Commit both files before the batch runs.
     - **encoder:** `encoder_lr` with `C` and threshold mode.
     - **ensemble:** the best linear trial plus the best encoder trial.
  6. **Never do these:**
     - edit any file under `freeze.frozen`, past batches, or `experiments/frozen/*`;
     - open `data/umich_emotion_eval.csv` or anything outside the worktree;
     - pass `--holdout`;
     - create or move tags, push, rebase, reset, amend, or work on `main`.

     The harness's freeze-tag check makes these violations visible, and `run-batch` refuses to run after one.
- [ ] **Step 2: Write `loop-settings.json`.** These are Claude Code permission deny rules for the loop session, relative to the worktree root:
  - `Edit`/`Write` on `./model/experiments/protocol.toml`, `./model/experiments/AGENT.md`, `./model/experiments/loop-settings.json`, `./model/qexp/**`, `./model/qcnn/**`, `./model/data/umich_emotion_*.csv`, `./model/data/MANIFEST.json`, `./model/data/groups.csv`, `./model/experiments/frozen/**` and `./model/experiments/runs/baseline/**`;
  - `Read` on `./model/data/umich_emotion_eval.csv`;
  - `Bash(git tag:*)`, `Bash(git push:*)`, `Bash(git reset:*)`, `Bash(git rebase:*)`, `Bash(git commit --amend:*)`, `Bash(git checkout:*)`, `Bash(rm:*)`.

  These rules are a speed bump (Bash can still write files), and `check_frozen` is the backstop. Call the result tamper-evident, not tamper-proof.
- [ ] **Step 3: The owner freezes the protocol.**
  - The owner reviews `protocol.toml`. In particular:
    - `max_trials = 96` is a safety cap the owner may change.
    - `min_gain = 0.005` (spec value) is about one label decision (0.0038 measured), while the dev bootstrap SD is about 0.032, so the plateau rule fires on noise. Since a plateau now switches the category instead of stopping, the cost is an early switch.
    - Check the human-ceiling result from Task 6 Step 6 against `search.target` = 0.85.
  - The owner commits (`git commit -m "exp: freeze protocol"`) and creates the tag: `git tag exp-freeze-1`.
- [ ] **Step 4: Run batch 1 by hand.**
  - Run `.venv/bin/python -m qexp.trials run-batch && .venv/bin/python -m qexp.trials report`.
  - Expected: four run dirs with `status: ok`. `t02` (CNN) will score well below the TF-IDF trials. The declared TF-IDF baseline is expected near 0.68–0.71 dev out-of-fold (measured by the plan reviewer).
  - Expected status: `"next_action": "propose"`, unless any score is ≥ 0.85.
  - Commit the results.
- [ ] **Step 5: Start the loop.** From the worktree root, run `claude --settings model/experiments/loop-settings.json`, then `/loop Follow model/experiments/AGENT.md for exactly one iteration.` (self-paced). The loop ends itself on a `stop_*` status.

### Task 11: Quiz effect and crisis check

**Files:** Create `model/web/scripts/rank-eval.mjs`, `model/web/test/rank-eval.test.js`, `model/qexp/crisis.py`, `model/tests/test_qexp_crisis.py`. Modify `model/qexp/final.py` (add `production_gate` and the `gate` subcommand), `model/tests/test_qexp_final.py`, `model/qcnn/train.py:97-100` (zero-negatives guard), `model/tests/test_train.py`, `model/web/test/classify.test.js` (bundle dir from `QCNN_BUNDLE_DIR`, default `./fixtures/`).

**Interfaces:**
- `rankEval(resources, scenarios, scoresByModel) -> {n, tieSensitive, perModel: {name: {hitAt3, changedVsNull}}}`, exported from `rank-eval.mjs`.
  - Each scenario is `{id, answers, relevant: [resourceId]}`.
  - `scoresByModel[name][scenarioId]` is a 7-label emotion object.
  - A scenario is **tie-sensitive** when `route()` output with `model: null` differs from the output under any of the 7 one-hot emotion vectors. This calls `route` as-is and duplicates none of its logic.
  - CLI: `node scripts/rank-eval.mjs resources.json scenarios.json name=scores.json…`.
- `crisis.wilson(k: int, n: int, ci: float) -> tuple[float, float]`; `crisis.report(protocol) -> dict` with keys `threshold, min_dev_positive, dev{recall, recall_ci, fpr, fpr_ci, n_pos, n_neg}, test{same}`; CLI `python -m qexp.crisis`, which writes `experiments/final/crisis-report.json`.
- `final.production_gate(protocol) -> dict` with CLI `python -m qexp.final gate`. It reads `final/independent-report.json`, `final/quiz-effect.json`, `final/crisis-report.json`, `experiments/holdout_agreement.json` and the CAPS sign-off file. It writes `final/production-gate.json` as `{gate_name: {"status": "pass"|"fail"|"blocked", "value", "required"}, "ready": bool}`. `ready` is true only when every gate passes. A missing input file makes its gates `blocked`, never `pass`. The gate names are `emotion_macro_f1, emotion_ci_lower, emotion_per_label, emotion_support, emotion_vs_shipped, ranking_non_inferior, crisis_recall, crisis_fpr, crisis_signoff, browser_parity`. Every required value comes from `protocol["production"]`.

- [ ] **Step 1: Write the failing tests:**
  - JS:
    - `tie-sensitive only when emotion can change the output`: two resources with equal rule scores and different emotion tags count as sensitive; unequal rule scores don't.
    - `hitAt3 counts scenarios with a relevant id in the top 3`.
    - `changedVsNull counts top-3 differences from the null model`.
    - Fixtures use the `mk()` shape from `route.test.js`.
  - Python:
    - `test_wilson_zero_of_25`: `wilson(0, 25, 0.95) == pytest.approx((0.0, 0.1332), abs=1e-4)`.
    - `test_wilson_all_73_clears_production_recall`: `wilson(73, 73, 0.95)[0] >= 0.95` and `wilson(72, 72, 0.95)[0] < 0.95`.
    - `test_gate_blocked_without_independent_report` (`tests/test_qexp_final.py`): with no report files, every emotion gate is `blocked` and `ready` is False.
    - `test_gate_lowers_macro_target_when_agreement_low`: agreement `macro_f1_a_vs_b = 0.72` and candidate 0.68 make `emotion_macro_f1` `pass` with `required == pytest.approx(0.67)`.
    - `test_gate_fails_per_label_floor`: one label's F1 at 0.55 makes `emotion_per_label` `fail` and `ready` False.
    - `test_gate_ready_when_all_pass`: fixture JSONs meeting every value give `ready` True.
    - `test_crisis_split_without_negatives_raises` (in `test_train.py`): use the existing `_seed(tmp_path, crisis)` and `_args(tmp_path, "crisis")` helpers with a crisis CSV whose dev split has 20 positives and no negatives. `main(...)` raises `ValueError` matching "negative" before any checkpoint is written.
- [ ] **Step 2: Run** `(cd web && npx vitest run test/rank-eval.test.js)` and `.venv/bin/python -m pytest tests/test_qexp_crisis.py tests/test_train.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement.**
  - `wilson` gets its z from `scipy.stats.norm.ppf((1 + ci) / 2)`.
  - `report` uses `qcnn.train.pick_threshold` on dev, the crisis protocol unchanged.
  - The `train.py` guard sits next to the positives check and fails before training.
  - `classify.test.js` reads `process.env.QCNN_BUNDLE_DIR`, and its length assertion becomes `toBeGreaterThanOrEqual(11)`.
- [ ] **Step 4: Run** both suites in full. Expected: PASS.
- [ ] **Step 5: Commit:** `git commit -m "feat(qexp): rank-eval through route(), crisis report with Wilson CIs; guard zero negatives"`
- [ ] **Step 6: Run the quiz-effect checks on the frozen candidate.** Write `experiments/final/quiz-effect.json` with three keys, recorded separately from classifier F1:
  - **`browser_parity`:** if the frozen candidate's family is `cnn_ckpt`, write a bundle with `qcnn.export._write(dir, emo_pt, cri_pt, threshold, "exp")` and run `QCNN_BUNDLE_DIR=<dir> npx vitest run test/classify.test.js`. Record pass/fail. Otherwise record `{"status": "not_applicable", "reason": "<family> has no browser implementation; deployment needs a follow-up plan (on-device only)"}`.
  - **`ranking`:** blocked until the team commits `experiments/quiz/resources.json` (the real catalog with emotion tags) and `experiments/quiz/scenarios.json` (representative answers plus human-judged relevant ids). Then run `qexp.final scores` for the candidate and the baseline, then `node scripts/rank-eval.mjs`. Record `tieSensitive / n`; if it is 0, no classifier change can affect quiz results.
  - **`crisis`:** the `python -m qexp.crisis` output, plus a note that FPR uses only the seed's hard negatives (`train.py:96`).
- [ ] **Step 7: Run the production gate.** Run `.venv/bin/python -m qexp.final gate`. Expected now: `ready: false`, with the emotion gates `blocked` (no independent report) and `crisis_recall` `fail` (25 test positives give a Wilson lower bound of 0.867). Commit `experiments/final/` with `git commit -m "exp: production gate status"`.

---

## Operating the experiment (order and gates)

| Step | Who | Gate to pass |
|---|---|---|
| Tasks 1–4 | implementer | `reproduce.json` written; `DISCREPANCY.md` reviewed (milestone 1) |
| Task 5, then the holdout procedure | implementer, then the team | starts right after Task 4 and runs in parallel; IRB determination before any collection |
| Task 6 plus guide sign-off | implementer, then the owner | `MANIFEST.json` committed; relabeling only after sign-off |
| Tasks 7–10 | implementer, then the owner | human ceiling recorded; owner commits the protocol and creates tag `exp-freeze-1`; batch 1 results committed |
| Loop | Claude Code `/loop` with AGENT.md | stops on `stop_confirmed`, `stop_budget` or `stop_exhausted` |
| Holdout freeze, then `qexp.final evaluate … --holdout DIR` | a human, outside the loop session | lock hashes match; runs once |
| Task 11 | implementer | catalog and scenarios exist for the ranking part |
| `qexp.final gate` | owner | `production-gate.json` says `ready: true`; only then may the model ship |

A "target reached" claim is valid only from a confirmation on the benchmark, labeled synthetic. A "ready for production" claim is valid only from `experiments/final/production-gate.json` with every gate `pass`. A dev score alone is labeled as such.

Not in this plan: browser deployment of a non-CNN candidate, restoring random crisis negatives (`train.py:96`, owner decision), fixing `export/metrics.json` so `export_all` passes its gate, fine-tuning a transformer end-to-end, and a `new_family` category. The plan reviewer flagged agent-written model code running inside the harness as the largest gaming risk, so new model families need a human-reviewed plan.
