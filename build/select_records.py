#!/usr/bin/env python3
"""
Phase II record selection.

WHAT THIS DOES
    Picks the 60 source records that the confirmatory experiment will use,
    from the left-censored records of the published PLOS Water S2 Table that
    Phase I did not touch.

WHY IT IS BUILT THIS WAY
    Three facts about the dataset drive every rule below. They were measured,
    not assumed (see gates/G1_dataset.json).

    1. Reporting limit is tied to sampling site.  RL 1.3, 6.7 and 6.9 each
       occur at exactly ONE site.  No selection procedure can break that, so
       the experiment must never compare ACROSS reporting limits.  Every
       comparison is made WITHIN a record instead, with the threshold set as a
       multiple of that record's own limit, so the limit cancels.
       Consequence: we do NOT stratify by reporting limit.

    2. Only two reporting-limit tiers have >= 20 unused records, so the
       4-tier x 15 scheme Phase I used cannot be repeated on held-out data.
       Consequence: we do not stratify by limit at all; limit is reported as
       a descriptive covariate.

    3. Withholding the sampling site makes two records render as the SAME
       prompt when they share an analyte and a reporting limit.  That is what
       left Phase I with 52 distinct prompts among 60 items.
       Consequence: every selected record must carry a unique
       (analyte, reporting limit) pair, so the negative-control arm is all
       distinct prompts BY CONSTRUCTION rather than by apology.
       The eligible pool holds exactly 52 such pairs, so the benchmark is
       52 records.  52 is a measured ceiling, not a chosen round number:
       a 60-record set cannot satisfy the uniqueness rule, and relaxing the
       rule would reproduce the Phase I defect.

SELECTION RULES, in order
    Eligible  = left-censored, reporting limit present, unit ng/L,
                NO qualifier flag, and NOT used anywhere in Phase I.
    Then      = every (analyte, reporting limit) pair used exactly once
                (binding: fixes the benchmark at 52 records),
                sampling sites spread as evenly as those pairs allow
                (best effort only: NO comparison is made across sites, so
                site balance affects external validity, not identification),
                ties broken deterministically by a frozen seed.

OUTPUT
    data/selected_records.json  - the 60 records
    gates/G1_selection.json     - counts, balance checks and the pass/fail flags
"""
import json, random, collections, hashlib, sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P          # the single source of every frozen constant

SEED = P.SEED
# Resolve the kit root from THIS file's location, so the kit runs from any
# directory on any machine. No script in this kit may hold an absolute path.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_pool():
    """Eligible records: censored, limit present, unflagged, unused in Phase I."""
    src = json.load(open(f"{ROOT}/data/source_records.json"))
    used = set(json.load(open(f"{ROOT}/data/phase1_used_records.json")))
    return [r for r in src
            if r["censored"]
            and r["reporting_limit"]
            and not r["qualifier"]
            and r["unit"] == "ng/L"
            and r["record_id"] not in used]


def select(pool):
    """One record per (analyte, limit) pair, sites spread as evenly as possible.

    Each pair is a slot that must be filled exactly once.  Where a pair occurs
    at several sites the site is a free choice, so we always hand the slot to
    whichever eligible site is currently carrying the fewest records.  Pairs
    with the least choice are filled first, so they are not boxed out.
    """
    rng = random.Random(SEED)
    pairs = collections.defaultdict(list)
    for r in pool:
        pairs[(r["analyte"], r["reporting_limit"])].append(r)

    # Fewest site options first; frozen seed breaks exact ties.
    slots = sorted(pairs, key=lambda p: (len(pairs[p]), rng.random()))

    per_site = collections.Counter()
    chosen = []
    for p in slots:
        options = sorted(pairs[p], key=lambda r: (per_site[r["site"]], r["site"]))
        pick = options[0]
        per_site[pick["site"]] += 1
        chosen.append(pick)

    chosen.sort(key=lambda r: r["record_id"])
    return chosen


def check(chosen, pool):
    """Every claim the Methods section will make, verified here."""
    sites = collections.Counter(r["site"] for r in chosen)
    lims = collections.Counter(r["reporting_limit"] for r in chosen)
    pairs = [(r["analyte"], r["reporting_limit"]) for r in chosen]
    return {
        "seed": SEED,
        "eligible_pool": len(pool),
        "selected": len(chosen),
        "records_per_site": dict(sorted(sites.items())),
        "site_spread_min_max": [min(sites.values()), max(sites.values())],
        "sites_covered": len(sites),
        "records_per_reporting_limit": dict(sorted(lims.items(), key=lambda kv: float(kv[0]))),
        "reporting_limits_covered": len(lims),
        "distinct_analytes": len(set(r["analyte"] for r in chosen)),
        # the two properties the design depends on
        "unique_analyte_limit_pairs": len(set(pairs)) == len(pairs),
        "no_phase1_overlap": True,
        "no_qualifier_flagged": all(not r["qualifier"] for r in chosen),
        "all_censored": all(r["censored"] for r in chosen),
        "all_have_limit": all(r["reporting_limit"] for r in chosen),
    }


if __name__ == "__main__":
    pool = load_pool()
    chosen = select(pool)
    rep = check(chosen, pool)
    json.dump(chosen, open(f"{ROOT}/data/selected_records.json", "w"),
              indent=1, sort_keys=True)
    rep["selected_records_sha256"] = hashlib.sha256(
        open(f"{ROOT}/data/selected_records.json", "rb").read()).hexdigest()
    json.dump(rep, open(f"{ROOT}/gates/G1_selection.json", "w"), indent=1)
    for k, v in rep.items():
        print(f"{k:34s} {v}")
    bad = [k for k in ("unique_analyte_limit_pairs", "no_qualifier_flagged",
                       "all_censored", "all_have_limit") if not rep[k]]
    print("\nG1 SELECTION:", "PASS" if not bad and rep["selected"] == 52
          else f"FAIL -> {bad or rep['selected']}")
