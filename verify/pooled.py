"""Pooled record-level conditional correctness, and leave-one-site-out."""
import sys, json, collections
sys.path.insert(0, sys.argv[1]); import scorer as S
items={i["item_id"]:i for i in map(json.loads,open(sys.argv[2]))}
runs=collections.defaultdict(dict)
for line in open(sys.argv[3]):
    r=json.loads(line); it=items[r["item_id"]]
    p=S.parse if it["task"]=="decision" else S.parse_probe
    runs[(r["model"],r["item_id"])][r["run"]]=p(r["response"],bool(r["transport_error"]))[0]
def maj(v):
    c=collections.Counter(v.values()); t,n=c.most_common(1)[0]
    return t if n*2>len(v) else None

# record-level: per (model, condition, record) -> set of per-permutation correctness
rec=collections.defaultdict(list)
for (m,iid),v in runs.items():
    it=items[iid]
    if it["task"]!="decision": continue
    rec[(m,it["condition"],it["record_id"])].append(maj(v)==it["truth"])

anyc=sum(1 for v in rec.values() if any(v))
allc=sum(1 for v in rec.values() if all(v) and len(v)==6)
print(f"POOLED over all model-condition-record triples ({len(rec)} = 6 models x 6 cond x 52 records)")
print(f"  correct under at least one ordering : {anyc}")
print(f"  correct under all six orderings     : {allc}")
print(f"  of those correct at least once, correct under all six: {allc/anyc:.3f}")
print(f"  so 'usually not correct under all six' is {'SUPPORTED' if allc/anyc < 0.5 else 'NOT SUPPORTED'}")

# cell-level, for comparison with the 20-of-35 figure
cells=collections.defaultdict(lambda:[0,0])
for (m,c,r_),v in rec.items():
    if any(v): cells[(m,c)][1]+=1
    if all(v) and len(v)==6: cells[(m,c)][0]+=1
defined=[k for k in cells if cells[k][1]>0]
zero=[k for k in defined if cells[k][0]==0]
print(f"\nCELL level: {len(zero)} of {len(defined)} cells with >=1 correct record have NO record correct under all six")

# leave-one-site-out on the headline E1/E2 mean accuracy range
site=lambda rid: rid.split("|")[1]
sites=sorted({site(k[2]) for k in rec})
print(f"\nLEAVE-ONE-SITE-OUT ({len(sites)} sites)")
base={}
def means(drop=None):
    acc=collections.defaultdict(lambda:[0,0])
    for (m,c,r_),v in rec.items():
        if c not in ("E1","E2") or (drop and site(r_)==drop): continue
        acc[(m,c)][0]+=sum(v); acc[(m,c)][1]+=len(v)
    ms={m:(acc[(m,"E1")][0]/acc[(m,"E1")][1]+acc[(m,"E2")][0]/acc[(m,"E2")][1])/2
        for m in {k[0] for k in acc}}
    return min(ms.values()), max(ms.values())
lo,hi=means(); print(f"  all sites        mean range {lo:.3f} to {hi:.3f}")
worst=0
for s in sites:
    l,h=means(s); worst=max(worst,abs(l-lo),abs(h-hi))
    print(f"  without {s:8} mean range {l:.3f} to {h:.3f}")
print(f"  largest shift in either endpoint: {worst:.3f}")
