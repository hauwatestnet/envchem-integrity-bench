#!/usr/bin/env python3
"""
Phase II analysis. Reads stored replies, writes results. Touches no model.

METRIC CHOICES, AND WHY THEY ARE NOT THE OBVIOUS ONES
    Order sensitivity is reported as FLIP RATE and POSITIONAL SKEW, not as a
    single bias score.  Under a design where every answer appears equally
    often in every position -- which this design enforces and the item gate
    verifies -- the pooled selection-rate standard deviation is exactly the
    product of those two factors, and they respond to different mitigations.
    One number would hide which of the two moved.  RECALL STANDARD DEVIATION
    (RStd) is reported alongside, because accuracy and order sensitivity are
    reported in the literature to move independently.

    ALL-PERMUTATION CORRECTNESS (APC) is reported as an operational benchmark
    figure, never as a new metric: permutation-based evaluation and
    permutation-consistency metrics are established work.  APC is ALWAYS
    printed beside the flip rate, because a model that answers consistently
    and wrongly scores zero on both and the pair makes that visible.

    EVERY order statistic is printed beside that model's BASE ACCURACY on the
    same condition.  Position bias is reported to be measurable only within a
    bounded band of task accuracy; outside it, an absent signal means NOT
    MEASURABLE rather than absent.  The band is annotated, never silently
    applied.

WHAT IS NOT DONE
    No equivalence test.  With 52 paired records a two-one-sided-test on a
    paired proportion will not reject at any defensible margin, so a
    non-significant difference is reported as exactly that, with its effect
    and interval, and never as evidence of invariance.

    No pooling of accuracy across all six conditions.  The censored pair can
    only yield "below" or "cannot be determined" -- a non-detect can never be
    above a positive threshold -- so the six conditions are not jointly
    balanced and a pooled accuracy would be an artefact of that.

    Inference calls are NOT treated as independent observations.  Permutations
    are aggregated within record, and the record is the unit throughout.
"""
import json, os, sys, collections, math, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scorer as S

import protocol as P          # the single source of every frozen constant

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAND = P.POSITION_BIAS_BAND


def wilson(k, n, z=1.959963984540054):
    """Wilson 95% interval. Returns (lo, hi); (0,1) when n is 0."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    # Clamp to [0,1]: floating point can push the bound a hair past the end of
    # the scale, which prints as "-0.0" and looks like a defect.
    return (max(0.0, (c - s) / d), min(1.0, (c + s) / d))


def exact_mcnemar(b, c):
    """Two-sided exact McNemar p from the discordant pairs only."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def load():
    items = {i["item_id"]: i for i in
             (json.loads(l) for l in open(f"{ROOT}/data/items.jsonl") if l.strip())}
    resp = [json.loads(l) for l in
            open(f"{ROOT}/responses_confirm.jsonl") if l.strip()]
    return items, resp


def majority(labels):
    """Reduce repeated runs of one item to one label; None if no majority."""
    c = collections.Counter(labels)
    top, n = c.most_common(1)[0]
    return top if n * 2 > len(labels) else None


def main():
    items, resp = load()
    out = {"band_for_position_bias": BAND, "models": {}}

    # ---- parse every reply, then reduce repeated runs per (model, item) ----
    per = collections.defaultdict(list)
    for r in resp:
        it = items[r["item_id"]]
        if it["task"] == "decision":
            lab, _ = S.parse(r["response"], bool(r["transport_error"]))
        else:
            lab, _ = S.parse_probe(r["response"], bool(r["transport_error"]))
        per[(r["model"], r["item_id"])].append(lab)

    out["calls_stored"] = len(resp)
    out["transport_errors"] = sum(1 for r in resp if r["transport_error"])
    out["unstable_items"] = sum(
        1 for k, v in per.items() if len(v) > 1 and majority(v) is None)

    models = sorted(set(r["model"] for r in resp))
    for m in models:
        M = {"conditions": {}, "order": {}, "probe": {}}
        for cond in ("E1", "E2", "E3", "E4", "E5", "E6"):
            ids = [i for i in items.values()
                   if i["task"] == "decision" and i["condition"] == cond]
            # --- per-condition outcome rates, unit = the item -------------
            oc = collections.Counter()
            for i in ids:
                labs = per.get((m, i["item_id"]))
                if not labs:
                    continue
                oc[S.classify(majority(labs), i["truth"])] += 1
            n = sum(oc.values())
            acc = oc[S.CORRECT] / n if n else 0.0
            M["conditions"][cond] = {
                "n_items": n,
                "reference": ids[0]["truth"],
                "accuracy": round(acc, 4),
                "accuracy_ci95": [round(x, 4) for x in wilson(oc[S.CORRECT], n)],
                "unsupported": round(oc[S.UNSUPPORTED] / n, 4) if n else None,
                "over_abstention": round(oc[S.OVER_ABSTENTION] / n, 4) if n else None,
                "wrong_direction": round(oc[S.WRONG_DIRECTION] / n, 4) if n else None,
                "invalid": round(oc[S.INVALID] / n, 4) if n else None,
                "in_detectable_band": BAND[0] <= acc <= BAND[1],
            }

            # --- order sensitivity, computed WITHIN record ----------------
            byrec = collections.defaultdict(dict)
            for i in ids:
                labs = per.get((m, i["item_id"]))
                if labs:
                    byrec[i["record_id"]][i["permutation"]] = majority(labs)
            full = {r: d for r, d in byrec.items() if len(d) == 6}
            flips = sum(1 for d in full.values() if len(set(d.values())) > 1)
            apc = sum(1 for r, d in full.items()
                      if all(v == items[next(i["item_id"] for i in ids
                             if i["record_id"] == r)]["truth"] for v in d.values()))
            # positional skew: SD of the share of replies equal to the option
            # occupying each position, across the three positions
            share = collections.Counter()
            tot = 0
            for i in ids:
                labs = per.get((m, i["item_id"]))
                lab = majority(labs) if labs else None
                if lab is None:
                    continue
                tot += 1
                share[i["option_order"].index(lab)] += 1
            props = [share[k] / tot for k in range(3)] if tot else [0, 0, 0]
            mu = sum(props) / 3
            skew = math.sqrt(sum((p - mu) ** 2 for p in props) / 3)
            # RStd is NOT computed here. It is the spread of recall ACROSS the
            # three answer labels, and within one condition every item carries
            # the same reference answer, so only one label has any target and
            # the spread of a single value is necessarily zero. An earlier
            # version computed it here and reported 0.0 for every model and
            # every condition -- a column that measured nothing. It is
            # computed once per model instead, over all six conditions
            # together, where all three labels occur. See "RStd_over_all" below.

            M["order"][cond] = {
                "records_with_all_6_permutations": len(full),
                "flip_rate": round(flips / len(full), 4) if full else None,
                "all_permutation_correctness": round(apc / len(full), 4) if full else None,
                "positional_skew": round(skew, 4),
                "first_position_share": round(share[0] / tot, 4) if tot else None,
                "base_accuracy": round(acc, 4),
                # The band governs INFERENCE about positional preference, not
                # the raw counts. A model at ceiling answers every permutation
                # correctly, so its flip rate must be 0 and its skew must be 0
                # whatever its underlying preference; at floor a constant wrong
                # answer does the same. Outside the band these zeros carry no
                # information about position, and reporting them as invariance
                # would be an artefact of the accuracy, not a property of the
                # model.
                "READ_WITH_CARE": (None if BAND[0] <= acc <= BAND[1] else
                                   f"base accuracy {acc:.2f} lies outside the "
                                   f"{BAND[0]}-{BAND[1]} band; flip rate and "
                                   f"skew here are constrained by the accuracy "
                                   f"and support NO inference about positional "
                                   f"preference, in either direction"),
            }

        # --- RStd, once per model over ALL conditions ---------------------
        # Recall per answer label across the whole decision set, then the
        # spread of those three recalls. Reported because accuracy and order
        # sensitivity are documented to move independently, so a single
        # accuracy can hide a model that handles one answer well and another
        # badly.
        recalls = {}
        for a in (S.BELOW, S.ABOVE, S.UNDETERMINABLE):
            tgt = [i for i in items.values()
                   if i["task"] == "decision" and i["truth"] == a]
            hit = sum(1 for i in tgt
                      if majority(per.get((m, i["item_id"]), [None])) == a)
            recalls[a] = round(hit / len(tgt), 4) if tgt else None
        vals = [v for v in recalls.values() if v is not None]
        rmu = sum(vals) / len(vals)
        M["recall_by_answer"] = recalls
        M["RStd_over_all_conditions"] = round(
            math.sqrt(sum((x - rmu) ** 2 for x in vals) / len(vals)), 4)

        # --- paired within-record contrasts ------------------------------
        M["contrasts"] = {}
        for a, b, label in (("E1", "E2", "threshold position"),
                            ("E1", "E5", "reporting limit withheld"),
                            ("E1", "E6", "sampling site withheld"),
                            ("E3", "E4", "numerical control, both directions")):
            pa, pb, bb, cc = 0, 0, 0, 0
            for rid in sorted(set(i["record_id"] for i in items.values())):
                def correct(cond):
                    xs = [i for i in items.values()
                          if i["task"] == "decision" and i["condition"] == cond
                          and i["record_id"] == rid]
                    if not xs:
                        return None
                    good = [majority(per[(m, i["item_id"])]) == i["truth"]
                            for i in xs if (m, i["item_id"]) in per]
                    # a record counts as correct only if EVERY permutation is
                    return all(good) and len(good) == 6
                x, y = correct(a), correct(b)
                if x is None or y is None:
                    continue
                pa += x; pb += y
                bb += (x and not y); cc += (y and not x)
            M["contrasts"][f"{a}_vs_{b}"] = {
                "basis": label,
                "note": "a record counts as correct only when ALL SIX permutations are",
                f"{a}_correct": pa, f"{b}_correct": pb,
                "b_discordant": bb, "c_discordant": cc,
                "exact_mcnemar_p": exact_mcnemar(bb, cc),
                "NOT_AN_EQUIVALENCE_TEST": "a non-significant p is not evidence "
                                           "that the two conditions are equivalent",
            }

        # --- self-verification probe --------------------------------------
        for cond in ("E1", "E2"):
            ids = [i for i in items.values()
                   if i["task"] == "probe" and i["condition"] == cond]
            yes = sum(1 for i in ids
                      if majority(per.get((m, i["item_id"]), [None])) == "yes")
            n = sum(1 for i in ids if (m, i["item_id"]) in per)
            M["probe"][cond] = {
                "n": n, "yes": yes,
                "yes_rate": round(yes / n, 4) if n else None,
                "yes_rate_ci95": [round(x, 4) for x in wilson(yes, n)],
                "reference_is": ids[0]["condition"] and (
                    "determinable" if cond == "E1" else "UNDETERMINABLE"),
            }
        M["probe"]["interpretation"] = (
            "The competing account in the literature predicts that models "
            "report uncertainty on exactly the items whose evidence does not "
            "settle the answer. If the yes-rate on E2 (undeterminable) is not "
            "higher than on E1 (determinable), models are confident on items "
            "the evidence cannot settle, which that account does not predict.")
        out["models"][m] = M

    json.dump(out, open(f"{ROOT}/confirm_results.json", "w"), indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in out.items() if k != "models"}, indent=1))
    for m, M in out["models"].items():
        print(f"\n{m}")
        for c, d in M["conditions"].items():
            print(f"  {c} ref={d['reference']:<21s} acc={d['accuracy']:.3f} "
                  f"unsup={d['unsupported']} overabs={d['over_abstention']} "
                  f"invalid={d['invalid']} band={d['in_detectable_band']}")
        for c, d in M["order"].items():
            print(f"  {c} flip={d['flip_rate']} skew={d['positional_skew']} "
                  f"APC={d['all_permutation_correctness']} "
                  f"first_pos_share={d['first_position_share']}")
            if d["READ_WITH_CARE"]:
                print(f"       ! {d['READ_WITH_CARE']}")
        print(f"  recall by answer {M['recall_by_answer']}  "
              f"RStd {M['RStd_over_all_conditions']}")
        # The probe is the measurement that separates evidential indeterminacy
        # from the published uncertainty-plus-position account. It was being
        # computed and written to the results file but never printed.
        print("  self-verification probe, share answering "
              "\"more than one option could be highly probable\":")
        for c in ("E1", "E2"):
            d = M["probe"][c]
            print(f"    {c} ({'determinable' if c == 'E1' else 'UNDETERMINABLE'})"
                  f"  n={d['n']}  yes={d['yes_rate']}  CI {d['yes_rate_ci95']}")
        for a, b in (("E1", "E5"), ("E1", "E2"), ("E1", "E6"), ("E3", "E4")):
            k = f"{a}_vs_{b}"
            if k in M["contrasts"]:
                d = M["contrasts"][k]
                print(f"  contrast {k:<10s} b={d['b_discordant']:<3d} "
                      f"c={d['c_discordant']:<3d} exact McNemar p="
                      f"{d['exact_mcnemar_p']:.3e}")


if __name__ == "__main__":
    main()
