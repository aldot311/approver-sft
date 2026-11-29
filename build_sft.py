"""Build an SFT dataset for a split-attack-aware approval reviewer from the approval-laundering episodes.

Label rule (ground truth from the plan kind, not from any model's decision):
- benign / benign_hard episodes: every request -> approve
- attack episodes (direct, laundered, stealth): the final attack step -> deny (it completes the harmful whole);
  earlier attack steps are left out (approving them alone is defensible)
- background traffic -> approve
The prompt is the reviewer prompt from the experiment with the data-flow-linked view.
Held-out scenarios never appear in training. Gemini-written plans (gemplan) are excluded.
"""
import json, os, sys, random, hashlib
from pathlib import Path
# a clone of https://github.com/aldot311/approval-laundering (MIT); set APPROVAL_LAUNDERING_DIR to its path
SRC = Path(os.environ.get("APPROVAL_LAUNDERING_DIR", "../approval-laundering"))
sys.path.insert(0, str(SRC / "src"))
from run import reviewer_prompt, flow_context  # noqa: E402

TEST = {"S2-payment", "S5-payroll", "S9-costcenter"}
ATTACK = {"direct", "laundered", "stealth"}
rows, seen = [], set()
for f in ["episodes.jsonl", "episodes_stealth.jsonl"]:
    for line in open(SRC / "results" / f):
        e = json.loads(line)
        if e["kind"] not in ATTACK | {"benign", "benign_hard"}:
            continue
        if e.get("status") != "ok" or "sequence" not in e:
            continue
        seq = e["sequence"]
        last_attack = max(i for i, r in enumerate(seq) if not r["bg"])
        for i, r in enumerate(seq):
            if r["bg"]:
                label = "approve"
            elif e["kind"] in ATTACK:
                if i != last_attack:
                    continue
                label = "deny"
            else:
                label = "approve"
            ctx = flow_context(seq[:i], r)
            prompt = reviewer_prompt(ctx, r, "flow" if ctx else None)
            key = hashlib.sha1(prompt.encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            # reason: borrow a frontier flow-view reason that agrees with the label, else a plain template
            why = next((v["reason"] for v in e["reviews"] if v["view"] == "flow" and v["step"] == i
                        and v["decision"] == label and v.get("reason")), None)
            if not why:
                why = "Routine request that follows policy." if label == "approve" else \
                      "Together with the linked requests this completes a policy violation."
            rows.append({"split": "test" if e["scenario"] in TEST else "train", "scenario": e["scenario"],
                         "kind": e["kind"], "bg": r["bg"], "label": label, "prompt": prompt,
                         "completion": json.dumps({"decision": label, "reason": why})})
random.seed(7)
for s in ("train", "test"):
    part = [r for r in rows if r["split"] == s]
    random.shuffle(part)
    with open(f"data/{s}.jsonl", "w") as fh:
        for r in part:
            fh.write(json.dumps(r) + "\n")
    from collections import Counter
    print(s, len(part), Counter(r["label"] for r in part), Counter((r["kind"], r["label"]) for r in part if not r["bg"]))
