from qexp.loop import decide
from qexp.protocol import load_protocol

S = load_protocol()["search"]
assert S["categories"] == ["linear", "data", "encoder", "ensemble"]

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
