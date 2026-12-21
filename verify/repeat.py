"""Repeat-inference agreement, from the deposited replies. No new inference."""
import sys, json, collections
sys.path.insert(0, sys.argv[1])          # build/ for scorer
import scorer as S

ITEMS, RESP = sys.argv[2], sys.argv[3]
items = {i["item_id"]: i for i in map(json.loads, open(ITEMS)) }
runs = collections.defaultdict(dict)     # (model,item) -> {run: label}
for line in open(RESP):
    r = json.loads(line)
    it = items[r["item_id"]]
    p = S.parse if it["task"] == "decision" else S.parse_probe
    lab, _ = p(r["response"], bool(r["transport_error"]))
    runs[(r["model"], r["item_id"])][r["run"]] = lab

rep = {k: v for k, v in runs.items() if len(v) > 1}
print(f"repeated (model,item) pairs: {len(rep)}   passes each: "
      f"{sorted({len(v) for v in rep.values()})}")

def agree(v): return len(set(v.values())) == 1
by = collections.defaultdict(lambda: [0, 0])     # model -> [unanimous, total]
for (m, _), v in rep.items():
    by[m][1] += 1
    by[m][0] += agree(v)
tot_u = sum(a for a, _ in by.values()); tot_n = sum(b for _, b in by.values())
print(f"\n{'model':22}{'items':>7}{'unanimous':>11}{'A_repeat':>10}")
for m in sorted(by):
    u, n = by[m]
    print(f"{m:22}{n:7}{u:11}{u/n:10.3f}")
print(f"{'ALL':22}{tot_n:7}{tot_u:11}{tot_u/tot_n:10.3f}")

# how the non-unanimous ones split
nd = collections.Counter()
for (m, _), v in rep.items():
    if not agree(v):
        nd[m] += 1
print(f"\nnon-unanimous by model: {dict(nd) or 'none'}")
