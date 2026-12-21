"""First-pass-only accuracy vs the reported majority-reduced accuracy."""
import sys, json, collections
sys.path.insert(0, sys.argv[1]); import scorer as S
items = {i["item_id"]: i for i in map(json.loads, open(sys.argv[2]))}
runs = collections.defaultdict(dict)
for line in open(sys.argv[3]):
    r = json.loads(line); it = items[r["item_id"]]
    p = S.parse if it["task"] == "decision" else S.parse_probe
    runs[(r["model"], r["item_id"])][r["run"]] = p(r["response"], bool(r["transport_error"]))[0]

def majority(v):
    c = collections.Counter(v.values()); top, n = c.most_common(1)[0]
    return top if n * 2 > len(v) else None

acc = collections.defaultdict(lambda: [0, 0, 0])   # (model,cond)->[maj,first,n]
for (m, iid), v in runs.items():
    it = items[iid]
    if it["task"] != "decision": continue
    k = (m, it["condition"]); acc[k][2] += 1
    acc[k][0] += S.classify(majority(v), it["truth"]) == S.CORRECT
    acc[k][1] += S.classify(v[1], it["truth"]) == S.CORRECT

worst = (0, None)
print(f"{'model':22}{'cond':6}{'majority':>10}{'first':>9}{'diff':>8}")
for k in sorted(acc):
    mj, fs, n = acc[k]
    d = abs(mj/n - fs/n)
    if d: print(f"{k[0]:22}{k[1]:6}{mj/n:10.4f}{fs/n:9.4f}{d:8.4f}")
    if d > worst[0]: worst = (d, k)
print(f"\nlargest absolute difference: {worst[0]:.4f} at {worst[1]}")
print("cells where the two differ:",
      sum(1 for k in acc if acc[k][0] != acc[k][1]), "of", len(acc))
