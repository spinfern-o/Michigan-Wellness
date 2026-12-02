"""The loop policy: what the agent does next. Pure decide() plus status() over the committed run records."""
import argparse
import json
import math
from pathlib import Path

from qexp.protocol import load_protocol, resolve


def analyze(state: dict, search: dict) -> dict:
    """Running best, per-batch gains, plateaued categories, confirmation candidates."""
    confs = state["confirmations"]
    failed = {c["trial_id"] for c in confs if not c["passed"]}
    tried = {c["trial_id"] for c in confs}
    ok = [t for t in state["trials"] if t["macro_f1"] is not None]
    usable = [t for t in ok if t["id"] not in failed]  # a trial that failed confirmation no longer counts as best
    candidates = sorted((t for t in ok if t["macro_f1"] >= search["target"] and t["id"] not in tried),
                        key=lambda t: (-t["macro_f1"], t["batch"], t["id"]))

    batches: dict[int, dict] = {}
    for t in state["trials"]:
        b = batches.setdefault(t["batch"], {"id": t["batch"], "category": t["category"], "best": None})
        if t in usable and (b["best"] is None or t["macro_f1"] > b["best"]):
            b["best"] = t["macro_f1"]
    running = state["baseline_dev"] if state["baseline_dev"] is not None else -math.inf
    gains: dict[str, list[float]] = {c: [] for c in search["categories"]}
    ordered = [batches[k] for k in sorted(batches)]
    for b in ordered:
        new = running if b["best"] is None else max(running, b["best"])
        b["gain"] = math.inf if running == -math.inf and new != -math.inf else new - running
        running = new
        gains.setdefault(b["category"], []).append(b["gain"])
    p = search["patience_batches"]
    plateaued = [c for c, g in gains.items() if len(g) >= p and all(x < search["min_gain"] for x in g[-p:])]
    open_cats = [c for c in search["categories"] if c not in plateaued]
    untried = [c for c in search["categories"] if not gains.get(c)]
    best = max(usable, key=lambda t: (t["macro_f1"], -t["batch"]), default=None)
    return {"batches": ordered, "plateaued": plateaued, "next_category": (untried or open_cats or [None])[0],
            "candidates": [t["id"] for t in candidates], "best_trial": best and best["id"],
            "best_dev": best and best["macro_f1"], "trials_used": len(state["trials"]),
            "confirmations_used": len(confs), "confirmed": any(c["passed"] for c in confs)}


def decide(state: dict, search: dict) -> str:
    a = analyze(state, search)
    if a["confirmed"]:
        return "stop_confirmed"
    if a["candidates"]:
        return "confirm" if a["confirmations_used"] < search["max_confirmations"] else "stop_budget"
    if a["trials_used"] >= search["max_trials"]:
        return "stop_budget"
    if not a["batches"]:
        return "propose"
    if a["batches"][-1]["category"] in a["plateaued"]:
        return "switch_category" if any(c not in a["plateaued"] for c in search["categories"]) else "stop_exhausted"
    return "propose"


def load_state(protocol: dict) -> dict:
    """Trials declared in trials.toml that have a finished run record, plus confirmations."""
    from qexp.trials import load_trials, read_metrics
    runs = resolve(protocol, protocol["runs_dir"])
    trials = []
    for t in load_trials(resolve(protocol, protocol["trials"])):
        m = read_metrics(runs / t["id"])
        if m is not None:
            trials.append({"id": t["id"], "batch": t["batch"], "category": t["category"],
                           "macro_f1": m.get("macro_f1") if m["status"] == "ok" else None})
    base = next((t["macro_f1"] for t in trials if t["id"] == protocol["search"]["baseline_trial"]), None)
    conf_path = runs / "confirmations.jsonl"
    confs = [json.loads(l) for l in conf_path.read_text().splitlines() if l.strip()] if conf_path.exists() else []
    return {"baseline_dev": base, "trials": trials, "confirmations": [{"trial_id": c["trial_id"], "passed": c["passed"]} for c in confs]}


def status(protocol: dict) -> dict:
    state = load_state(protocol)
    s = protocol["search"]
    a = analyze(state, s)
    return {"next_action": decide(state, s), "next_category": a["next_category"],
            "confirm_trial": a["candidates"][0] if a["candidates"] else None,
            "trials_used": a["trials_used"], "max_trials": s["max_trials"], "best_trial": a["best_trial"],
            "best_dev": a["best_dev"], "target": s["target"], "confirmations_used": a["confirmations_used"],
            "max_confirmations": s["max_confirmations"], "plateaued": a["plateaued"],
            "batches": [{k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in b.items()} for b in a["batches"]]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m qexp.loop")
    ap.add_argument("--protocol", type=Path, default=None)
    ap.add_argument("cmd", choices=["status"])
    a = ap.parse_args(argv)
    p = load_protocol(a.protocol) if a.protocol else load_protocol()
    print(json.dumps(status(p), indent=2))


if __name__ == "__main__":
    main()
