import json
import re
from pathlib import Path

from qexp.protocol import load_protocol

EXP = Path(__file__).resolve().parent.parent / "experiments"
ACTIONS = ["propose", "switch_category", "confirm", "stop_confirmed", "stop_budget", "stop_exhausted"]


def test_playbook_covers_every_next_action():
    text = (EXP / "AGENT.md").read_text()
    loop_src = (Path(__file__).resolve().parent.parent / "qexp" / "loop.py").read_text()
    assert set(re.findall(r'"(propose|confirm|switch_category|stop_\w+)"', loop_src)) == set(ACTIONS)  # what decide() can return
    assert all(a in text or (a.startswith("stop_") and "stop_*" in text) for a in ACTIONS)


def test_loop_settings_deny_edits_to_every_frozen_path():
    deny = json.loads((EXP / "loop-settings.json").read_text())["permissions"]["deny"]
    for path in load_protocol()["freeze"]["frozen"]:
        assert any(r.startswith("Edit(") and path in r for r in deny), path
    assert "Read(./model/data/umich_emotion_eval.csv)" in deny
    assert all(f"Bash(git {c}:*)" in deny for c in ("tag", "push", "reset", "rebase", "restore", "stash", "clean"))
    assert "Edit(./model/experiments/runs/**)" in deny and "Edit(./model/experiments/final/**)" in deny
