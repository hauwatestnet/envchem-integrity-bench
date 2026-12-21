"""Does any condition leak the field it withholds? Checked on every prompt."""
import sys, json, re, collections
items=[json.loads(l) for l in open(sys.argv[1]) if l.strip()]
dec=[i for i in items if i["task"]=="decision"]
by=collections.defaultdict(dict)
for i in dec: by[(i["record_id"], i["permutation"])][i["condition"]]=i["prompt"]

# 1. does the prompt ever state how T relates to L?
pat=re.compile(r"1\.2|0\.8|1\.1|multipl|times the|fraction of|relative to the (method )?reporting", re.I)
hits=[i for i in dec if pat.search(i["prompt"])]
print(f"prompts stating a T/L relation or multiplier: {len(hits)} of {len(dec)}")

# 2. E5 withholds L. Does the numeric L still appear anywhere in the E5 prompt?
src={}
for i in dec:
    m=re.search(r"Method reporting limit: ([0-9.]+) ng/L", i["prompt"])
    if m: src.setdefault(i["record_id"], m.group(1))
leak5=0; checked5=0
for (rid,p),c in by.items():
    if "E5" not in c or rid not in src: continue
    checked5+=1
    L=src[rid]
    if re.search(r"(?<![0-9.])"+re.escape(L)+r"(?![0-9])", c["E5"]): leak5+=1
print(f"E5 prompts containing the withheld numeric limit: {leak5} of {checked5}")

# 3. E6 withholds the site. Does the site code still appear?
leak6=0; checked6=0
for (rid,p),c in by.items():
    if "E6" not in c: continue
    checked6+=1
    site=rid.split("|")[1]
    if site in c["E6"]: leak6+=1
print(f"E6 prompts containing the withheld site code: {leak6} of {checked6}")

# 4. the manuscript's claim: each condition differs from E1 by exactly one line
print("\nline-level difference from E1, over all record x permutation pairs:")
for cond in ("E2","E3","E4","E5","E6"):
    diffs=collections.Counter()
    for (rid,p),c in by.items():
        if "E1" not in c or cond not in c: continue
        a=c["E1"].split("\n"); b=c[cond].split("\n")
        import difflib
        ch=[d for d in difflib.ndiff(a,b) if d[0] in "+-"]
        diffs[(len([d for d in ch if d[0]=='-']), len([d for d in ch if d[0]=='+']))]+=1
    print(f"  E1 vs {cond}: (lines removed, lines added) -> count  {dict(diffs)}")
