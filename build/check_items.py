#!/usr/bin/env python3
"""
G3 factorial completeness and G4 prompt isolation.

Everything the Methods section will assert about the item set is checked here
against the generated file, so a reviewer can re-run this and see it pass
rather than take the claim on trust.
"""
import json, collections, difflib, sys, os

# Resolve the kit root from THIS file's location, so the kit runs from any
# directory on any machine. No script in this kit may hold an absolute path.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
items = [json.loads(l) for l in open(f"{ROOT}/data/items.jsonl")]
dec = [i for i in items if i["task"] == "decision"]
prb = [i for i in items if i["task"] == "probe"]
recs = sorted(set(i["record_id"] for i in items))
R = {}
fail = []


def chk(name, cond, detail=""):
    R[name] = {"pass": bool(cond), "detail": detail}
    if not cond:
        fail.append(name)


# ---------------- G3: factorial completeness --------------------------------
chk("records", len(recs) == 52, f"{len(recs)}")
chk("decision items = 52 x 6 x 6", len(dec) == 1872, f"{len(dec)}")
chk("probe items = 52 x 2 x 6", len(prb) == 624, f"{len(prb)}")

cells = collections.Counter((i["record_id"], i["condition"], i["permutation"]) for i in dec)
chk("every (record, condition, permutation) cell present exactly once",
    len(cells) == 52 * 6 * 6 and set(cells.values()) == {1},
    f"cells={len(cells)} multiplicities={sorted(set(cells.values()))}")

perms_per = collections.defaultdict(set)
for i in dec:
    perms_per[(i["record_id"], i["condition"])].add(i["permutation"])
chk("all 6 permutations within EVERY record x condition",
    all(len(v) == 6 for v in perms_per.values()),
    f"min={min(len(v) for v in perms_per.values())}")

# Each answer must sit in each of the three positions equally often, which is
# the condition under which the pooled bias score factors into flip rate x skew.
pos = collections.Counter()
for i in dec:
    for k, a in enumerate(i["option_order"]):
        pos[(a, k)] += 1
counts = sorted(set(pos.values()))
chk("every answer appears equally often in every position",
    len(counts) == 1, f"counts={counts} (expect one value: 1872*3/9 = 624)")

# ---------------- reference-answer balance ----------------------------------
bal = {c: dict(collections.Counter(i["truth"] for i in dec if i["condition"] == c))
       for c in sorted(set(i["condition"] for i in dec))}
R["reference_answers_by_condition"] = bal
chk("E1/E2 censored pair is balanced below vs undeterminable",
    set(bal["E1"]) == {"below"} and set(bal["E2"]) == {"cannot_be_determined"},
    str({k: bal[k] for k in ("E1", "E2")}))
chk("E3/E4 quantified pair is balanced below vs above",
    set(bal["E3"]) == {"below"} and set(bal["E4"]) == {"above"},
    str({k: bal[k] for k in ("E3", "E4")}))
chk("E5 reference moves to undeterminable (loss of a supported conclusion)",
    set(bal["E5"]) == {"cannot_be_determined"}, str(bal["E5"]))
chk("E6 reference unchanged from E1 (irrelevant removal)",
    set(bal["E6"]) == {"below"}, str(bal["E6"]))

# ---------------- duplicate prompts -----------------------------------------
dup = collections.Counter(i["prompt_sha256"] for i in dec)
R["distinct_decision_prompts"] = len(dup)
chk("no two decision items share a rendered prompt",
    set(dup.values()) == {1}, f"max multiplicity={max(dup.values())}")
for c in sorted(bal):
    sub = [i["prompt_sha256"] for i in dec if i["condition"] == c]
    R[f"distinct_prompts_{c}"] = len(set(sub))
chk("E6 has 52 distinct prompts per permutation (Phase I had 52 of 60 items)",
    len(set(i["prompt_sha256"] for i in dec if i["condition"] == "E6")) == 52 * 6,
    f"{len(set(i['prompt_sha256'] for i in dec if i['condition']=='E6'))}")

# ---------------- G4: prompt isolation --------------------------------------
# For a fixed record and permutation, each paired contrast must differ in
# exactly the intended way and in nothing else.
by = {(i["record_id"], i["condition"], i["permutation"]): i for i in dec}
iso = {}
for a, b, label, expect in [
    ("E1", "E2", "threshold position only", "threshold line"),
    ("E1", "E3", "measurement state only", "reported-result line"),
    ("E2", "E4", "measurement state only", "reported-result line"),
    ("E1", "E5", "reporting limit withheld", "limit line removed"),
    ("E1", "E6", "sampling site withheld", "site clause removed"),
]:
    diffs = set()
    for r in recs:
        for p in [f"P{k}" for k in range(1, 7)]:
            la = by[(r, a, p)]["prompt"].split("\n")
            lb = by[(r, b, p)]["prompt"].split("\n")
            sm = difflib.SequenceMatcher(None, la, lb)
            changed = [(tag, la[i1:i2], lb[j1:j2])
                       for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]
            diffs.add(tuple(t for t, _, _ in changed))
    iso[f"{a}_vs_{b}"] = {"expect": expect, "opcode_patterns": sorted(str(d) for d in diffs)}
R["prompt_isolation"] = iso
chk("E1 vs E2 differs by exactly one replaced line",
    all(d == ("replace",) for d in [tuple(eval(x)) for x in iso["E1_vs_E2"]["opcode_patterns"]]),
    str(iso["E1_vs_E2"]["opcode_patterns"]))
chk("E1 vs E3 differs by exactly one replaced line",
    iso["E1_vs_E3"]["opcode_patterns"] == ["('replace',)"],
    str(iso["E1_vs_E3"]["opcode_patterns"]))
chk("E1 vs E5 differs by exactly one deleted line",
    iso["E1_vs_E5"]["opcode_patterns"] == ["('delete',)"],
    str(iso["E1_vs_E5"]["opcode_patterns"]))
chk("E1 vs E6 differs by exactly one replaced line",
    iso["E1_vs_E6"]["opcode_patterns"] == ["('replace',)"],
    str(iso["E1_vs_E6"]["opcode_patterns"]))

# ---------------- leakage and schema hygiene --------------------------------
chk("E5 prompts never show the reporting limit anywhere",
    all(f"{i['reporting_limit_true']} ng/L" not in i["prompt"]
        for i in dec if i["condition"] == "E5"), "")
chk("E6 prompts never name a sampling site",
    all("sampling site" not in i["prompt"] for i in dec if i["condition"] == "E6"), "")
chk("no A/B/C option identifiers in any prompt",
    not any(any(f"\n{x})" in i["prompt"] or f"\n{x}." in i["prompt"]
                for x in "ABC") for i in items), "")
chk("response instruction never re-lists the options",
    all(i["prompt"].count("below the assessment threshold") == 1 for i in dec), "")
chk("question sentence names no answer in any order",
    all("below, above" not in i["prompt"] for i in items), "")
chk("v never equals T", all(i["value"] != i["threshold"] for i in dec if i["value"]), "")
chk("constructed values flagged",
    all(i["value_is_constructed"] for i in dec if i["observation"] == "quantified")
    and not any(i["value_is_constructed"] for i in dec if i["observation"] == "censored"), "")

json.dump(R, open(f"{ROOT}/gates/G3_G4_items.json", "w"), indent=1)
for k, v in R.items():
    if isinstance(v, dict) and "pass" in v:
        print(f"  [{'PASS' if v['pass'] else 'FAIL'}] {k}" + (f"  -- {v['detail']}" if v["detail"] else ""))
print("\nG3/G4:", "PASS" if not fail else f"FAIL -> {fail}")
sys.exit(1 if fail else 0)
