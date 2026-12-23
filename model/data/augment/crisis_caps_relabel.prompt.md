`crisis_caps_relabel.csv`: no new text. Every row is a label-0 training row of `crisis_umich.csv` or `crisis_slang.csv` that holds a CAPS-list phrase, re-appended here as label 1 (split train). The originals are retired in `retired.csv` with a reason starting `CAPS 2026-12-22`. Generated 2026-12-23 for `docs/superpowers/plans/2026-12-22-caps-crisis-retrain.md`, Task 3.

Rule (CAPS rulings 2026-12-18, "kms" counts as crisis; 2026-12-22, playful slang and death idioms about death or self-harm count as crisis, joking or not): a row is relabelled if `scripts/crisis_loop.py::caps_hit` is true, i.e. its tokens hold one of the handoff-table phrases (`docs/q1-model-handoff.md`, keywordHit) as a whole token sequence: kms, kys, unalive, unaliving, unalived, sewerslide, ctb, catch the bus, kill my self, kill myself, i'm dead, im dead, killing me, want to die, wanna die, kill me, end me. Spelling tricks (k!ll myself) are left to the keyword list. Result: 53 rows (crisis_umich.csv 7, crisis_slang.csv 46).

A new file, not a re-append to the same file: `crisis_loop.extra_rows` drops retired rows by (file, text), so a relabelled row in its old file would be dropped too.

Command (run from `model/`, prints counts only):

```
PYTHONPATH=. .venv/bin/python - <<'PY'
import csv, importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("crisis_loop", "scripts/crisis_loop.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
A = Path("data/augment"); REASON = "CAPS 2026-12-22: joking slang and death idioms count as crisis; re-appended as label 1 in crisis_caps_relabel.csv"
gone = {(r["file"], r["text"]) for r in m._rows(A / "retired.csv")}
hits = list(dict.fromkeys((f, r["text"]) for f in ("crisis_umich.csv", "crisis_slang.csv") for r in m._rows(A / f)
                          if (f, r["text"]) not in gone and r["label"] == "0" and m.caps_hit(r["text"])))
with open(A / "retired.csv", "a", newline="") as fh:
    csv.writer(fh).writerows([[f, t, REASON] for f, t in hits])
with open(A / "crisis_caps_relabel.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([["text", "label", "split"], *[[t, 1, "train"] for t in dict.fromkeys(t for _, t in hits)]])
print(len(hits), {f: sum(x == f for x, _ in hits) for f in ("crisis_umich.csv", "crisis_slang.csv")})
PY
```
