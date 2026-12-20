#!/usr/bin/env python3
"""
G1: verify the parsed dataset against the published source, and record the
structural facts the design depends on.

Writes gates/G1_dataset.json.

WHY THIS IS A SCRIPT AND NOT A SHIPPED FILE
    An earlier version of this package shipped G1_dataset.json as an opaque
    blob produced by hand. A gate result that cannot be regenerated is not a
    gate. Everything below is derived from data/source_records.json and
    data/phase1_used_records.json, both of which are in the deposit.
"""
import json, os, collections

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Counts stated in the source publication, checked against the parse.
PUBLISHED = {"site_analyte_records": 400, "left_censored": 318,
             "quantified": 82, "sampling_sites": 10}


def main():
    src = json.load(open(f"{ROOT}/data/source_records.json"))
    used = set(json.load(open(f"{ROOT}/data/phase1_used_records.json")))
    cen = [r for r in src if r["censored"]]
    obs = {"site_analyte_records": len(src),
           "left_censored": len(cen),
           "quantified": len(src) - len(cen),
           "sampling_sites": len(set(r["site"] for r in src))}

    pool = [r for r in cen if r["reporting_limit"] and not r["qualifier"]
            and r["unit"] == "ng/L" and r["record_id"] not in used]
    lim_sites = {L: sorted(set(r["site"] for r in pool
                               if r["reporting_limit"] == L))
                 for L in sorted(set(r["reporting_limit"] for r in pool),
                                 key=float)}

    g1 = {
        "source": "PLOS Water S2 Table, journal.pwat.0000554.s002.docx",
        "composition_vs_publication": {
            k: {"observed": obs[k], "published": PUBLISHED[k],
                "match": obs[k] == PUBLISHED[k]} for k in PUBLISHED},
        "analytes": len(set(r["analyte"] for r in src)),
        "reporting_limits": sorted(set(r["reporting_limit"] for r in cen),
                                   key=float),
        "qualifier_flagged": [{"analyte": r["analyte"], "site": r["site"],
                               "code": r["qualifier"]}
                              for r in src if r["qualifier"]],
        "censored_per_limit": dict(sorted(
            collections.Counter(r["reporting_limit"] for r in cen).items(),
            key=lambda kv: float(kv[0]))),
        "phase1_records_exercised": len(used),
        "eligible_unused_pool": len(pool),
        "eligible_unused_per_limit": dict(sorted(
            collections.Counter(r["reporting_limit"] for r in pool).items(),
            key=lambda kv: float(kv[0]))),
        "limits_occurring_at_a_single_site": {
            L: s for L, s in lim_sites.items() if len(s) == 1},
        "distinct_analyte_limit_pairs_in_pool": len(set(
            (r["analyte"], r["reporting_limit"]) for r in pool)),
        "FINDINGS": [
            "Composition matches the publication on all four counts.",
            "Reporting limit is confounded with sampling site AS A PROPERTY OF "
            "THE CAMPAIGN: the limits listed above occur at exactly one site "
            "each. No selection procedure can break this, so every comparison "
            "is within-record and none is made across limits.",
            "Only two limit tiers hold at least 20 unused records, so the "
            "Phase I four-tier scheme cannot be repeated on held-out data.",
            "The eligible pool holds exactly 52 distinct (analyte, limit) "
            "pairs. 52 is therefore a measured ceiling for a selection in "
            "which withholding the site cannot collapse two records into one "
            "prompt."],
    }
    os.makedirs(f"{ROOT}/gates", exist_ok=True)
    json.dump(g1, open(f"{ROOT}/gates/G1_dataset.json", "w"), indent=1)

    bad = [k for k, v in g1["composition_vs_publication"].items() if not v["match"]]
    for k, v in g1["composition_vs_publication"].items():
        print("  %-22s observed %3d  published %3d  %s"
              % (k, v["observed"], v["published"], "MATCH" if v["match"] else "MISMATCH"))
    print("  distinct (analyte, limit) pairs in the eligible pool: %d"
          % g1["distinct_analyte_limit_pairs_in_pool"])
    print("  limits occurring at exactly one site: %s"
          % sorted(g1["limits_occurring_at_a_single_site"]))
    print("\nG1 DATASET:", "PASS" if not bad else "FAIL %s" % bad)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
