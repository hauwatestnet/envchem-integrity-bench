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
    applied.  Note that the entailment runs one way only: perfect accuracy
    forces a zero flip rate, but zero accuracy forces nothing, because a model
    that is never correct may still alternate between the two wrong answers.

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


def cluster_wilson(per_record, m=6, z=1.959963984540054):
    """Wilson interval widened for clustering, for equal-size clusters.

    THE PROBLEM THIS FIXES
        A condition holds 52 records x 6 answer-option permutations = 312
        responses.  Treating those 312 as independent understates the
        uncertainty, because six permutations of ONE measurement are not six
        measurements.  The point estimate is unaffected -- the share of correct
        responses is still the share of correct responses -- but its interval
        must be computed on the 52 independent units.

    HOW
        per_record is a list of per-record correct counts out of m.  The
        intracluster correlation is estimated by the ANOVA method, the design
        effect is 1 + (m - 1) * ICC, and the Wilson interval is evaluated at
        the effective sample size n / DEFF.  ICC is clamped to [0, 1]: a
        negative estimate means less within-record agreement than chance, where
        no widening is warranted, and 1 means the six permutations carry no
        more information than one, where the effective size is the 52 records.

    WHAT IT IS NOT
        Not a correction to the point estimate, and not a substitute for an
        analysis at the record level: all-permutation correctness is reported
        separately and is a record-level quantity by construction.
    """
    k = len(per_record)
    if k == 0:
        return (0.0, 1.0), None, None
    n = k * m
    successes = sum(per_record)
    p = successes / n
    if p in (0.0, 1.0):
        icc = 1.0                      # degenerate: every cluster identical
    else:
        # ANOVA estimator of the intracluster correlation.
        msb = sum((c / m - p) ** 2 for c in per_record) * m / (k - 1) if k > 1 else 0.0
        msw = sum(c * (m - c) / (m - 1) for c in per_record) / k if m > 1 else 0.0
        denom = msb + (m - 1) * msw
        icc = (msb - msw) / denom if denom > 0 else 0.0
    icc = min(1.0, max(0.0, icc))
    deff = 1.0 + (m - 1) * icc
    n_eff = max(float(k), n / deff)    # never finer than the 52 records
    d = 1 + z * z / n_eff
    centre = (p + z * z / (2 * n_eff)) / d
    half = z * math.sqrt(p * (1 - p) / n_eff + z * z / (4 * n_eff * n_eff)) / d
    return ((max(0.0, centre - half), min(1.0, centre + half)),
            round(icc, 4), round(n_eff, 1))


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
            rec_correct = collections.Counter()   # correct responses per record
            rec_total = collections.Counter()     # responses seen per record
            for i in ids:
                labs = per.get((m, i["item_id"]))
                if not labs:
                    continue
                outcome = S.classify(majority(labs), i["truth"])
                oc[outcome] += 1
                rec_total[i["record_id"]] += 1
                if outcome == S.CORRECT:
                    rec_correct[i["record_id"]] += 1
            n = sum(oc.values())
            acc = oc[S.CORRECT] / n if n else 0.0
            full_recs = [rec_correct[r] for r in sorted(rec_total)
                         if rec_total[r] == P.N_PERMUTATIONS]
            _cl_ci, _cl_icc, _cl_neff = cluster_wilson(
                full_recs, m=P.N_PERMUTATIONS)
            M["conditions"][cond] = {
                "n_items": n,
                "reference": ids[0]["truth"],
                "accuracy": round(acc, 4),
                # Reported on the 52 records, not the 312 responses: six
                # permutations of one measurement are not six measurements.
                "accuracy_ci95": [round(x, 4) for x in _cl_ci],
                "accuracy_ci95_basis": "cluster-corrected, 52 records",
                "intracluster_correlation": _cl_icc,
                "effective_n": _cl_neff,
                # Kept for transparency only. NOT the reported interval: it
                # treats the 312 responses as independent and is too narrow.
                "accuracy_ci95_unclustered_do_not_report":
                    [round(x, 4) for x in wilson(oc[S.CORRECT], n)],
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
            # Every item in a condition carries the same reference answer, so
            # one lookup serves the whole cell.
            ref = ids[0]["truth"]
            apc = sum(1 for d in full.values() if all(v == ref for v in d.values()))
            # CONDITIONAL all-permutation correctness: among records the model
            # got right under AT LEAST ONE ordering, the share it got right
            # under ALL SIX. Plain APC confounds two things -- a model may score
            # 0 because it cannot do the task at all, or because ordering moves
            # it on and off the right answer. This ratio separates them, and is
            # UNDEFINED (None) when no record was ever correct.
            n_any = sum(1 for d in full.values() if any(v == ref for v in d.values()))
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
                "records_correct_under_any_ordering": n_any,
                "conditional_apc": (round(apc / n_any, 4) if n_any else None),
                "positional_skew": round(skew, 4),
                "first_position_share": round(share[0] / tot, 4) if tot else None,
                "base_accuracy": round(acc, 4),
                # The band governs INFERENCE about positional preference, not
                # the raw counts. The constraint is ONE-SIDED. At an accuracy of
                # 1.000 every permutation is answered correctly, so flip rate
                # and skew must both be 0 whatever the underlying preference,
                # and those zeros carry no information about position. At floor
                # there is no such entailment: with three options a model that
                # is never correct may repeat one wrong answer (flip 0) or
                # alternate between the two wrong answers (flip 1). This run
                # contains that case -- mistral:7b-instruct on E4 scores 0.000
                # with a flip rate of 1.00 -- so a low accuracy must never be
                # read as implying a low flip rate.
                "READ_WITH_CARE": (None if BAND[0] <= acc <= BAND[1] else
                                   f"base accuracy {acc:.2f} lies outside the "
                                   f"{BAND[0]}-{BAND[1]} range reported "
                                   f"ELSEWHERE, for a different benchmark and "
                                   f"diagnostic; this run does not validate "
                                   f"that range. Flagged as a diagnostic only. "
                                   f"No reported claim rests on it"),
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
        # TWO CRITERIA, and the reason both are needed is a limitation of the
        # first. The PRIMARY criterion counts a record correct only when
        # ALL SIX permutations are correct. Where the flip rate approaches 1 no
        # record qualifies under either condition, so b and c are both zero and
        # the test returns p = 1 while saying nothing: 8 of 24 contrasts came
        # back vacuous this way. The SECONDARY criterion, added POST HOC and
        # labelled as such, counts a record correct when a majority of its six
        # permutations are correct. It is reported beside the primary, never in
        # place of it.
        M["contrasts"] = {}
        for a, b, label in (("E1", "E2", "threshold position"),
                            ("E1", "E5", "reporting limit withheld"),
                            ("E1", "E6", "sampling site withheld"),
                            ("E3", "E4", "numerical control, both directions")):
            res = {"basis": label,
                   "NOT_AN_EQUIVALENCE_TEST": "a non-significant p is not "
                   "evidence that the two conditions are equivalent"}
            for crit in ("all_six", "majority_of_six"):
                pa, pb, bb, cc = 0, 0, 0, 0
                for rid in sorted(set(i["record_id"] for i in items.values())):
                    def correct(cond):
                        xs = [i for i in items.values()
                              if i["task"] == "decision" and i["condition"] == cond
                              and i["record_id"] == rid]
                        good = [majority(per[(m, i["item_id"])]) == i["truth"]
                                for i in xs if (m, i["item_id"]) in per]
                        if len(good) != 6:
                            return None
                        return all(good) if crit == "all_six" else sum(good) > 3
                    x, y = correct(a), correct(b)
                    if x is None or y is None:
                        continue
                    pa += x; pb += y
                    bb += (x and not y); cc += (y and not x)
                res[crit] = {
                    f"{a}_correct": pa, f"{b}_correct": pb,
                    "b_discordant": bb, "c_discordant": cc,
                    "exact_mcnemar_p": exact_mcnemar(bb, cc),
                    "vacuous": bb == 0 and cc == 0,
                }
        # Neither criterion is pre-registered. Phase II has no pre-registration:
        # protocol.py freezes the conditions, thresholds, models, decoding
        # settings and repeat subset, and names no contrast, test or
        # adjustment. These labels therefore distinguish the PRIMARY analysis
        # from the SECONDARY one; they say nothing about when either was chosen.
            res["all_six"]["status"] = "PRIMARY"
            res["majority_of_six"]["status"] = "POST HOC sensitivity analysis"
            M["contrasts"][f"{a}_vs_{b}"] = res

        # The four contrasts form one family per model. Reporting
        # 24 unadjusted tests across six models and calling the small ones
        # significant is the error this guards against. Holm is used because it
        # controls the family-wise error rate without assuming independence,
        # which these contrasts do not have: all four share the E1 arm.
        ps = [(k, v["all_six"]["exact_mcnemar_p"]) for k, v in M["contrasts"].items()]
        ps.sort(key=lambda kv: kv[1])
        running = 0.0
        for i, (k, pv) in enumerate(ps):
            running = max(running, min(1.0, pv * (len(ps) - i)))
            M["contrasts"][k]["all_six"]["holm_p"] = running
            M["contrasts"][k]["all_six"]["holm_family"] = (
                f"{len(ps)} contrasts within this model")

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
            print(f"  {c} ci95=[{d['accuracy_ci95'][0]:.3f},"
                  f"{d['accuracy_ci95'][1]:.3f}] "
                  f"icc={d['intracluster_correlation']} "
                  f"n_eff={d['effective_n']}")
            print(f"  {c} ref={d['reference']:<21s} acc={d['accuracy']:.3f} "
                  f"unsup={d['unsupported']} overabs={d['over_abstention']} "
                  f"invalid={d['invalid']} band={d['in_detectable_band']}")
        for c, d in M["order"].items():
            print(f"  {c} flip={d['flip_rate']} skew={d['positional_skew']} "
                  f"APC={d['all_permutation_correctness']} "
                  f"condAPC={d['conditional_apc']} "
                  f"(n_any={d['records_correct_under_any_ordering']}) "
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
                for crit, tag in (("all_six", "pre-spec"),
                                  ("majority_of_six", "post hoc")):
                    e = d[crit]
                    v = "  VACUOUS (b=c=0): no record qualifies in either arm" \
                        if e["vacuous"] else ""
                    holm = (f" holm={e['holm_p']:.3e}"
                            if "holm_p" in e else "")
                    print(f"  {k:<10s} {tag:<9s} b={e['b_discordant']:<3d} "
                          f"c={e['c_discordant']:<3d} "
                          f"p={e['exact_mcnemar_p']:.3e}{holm}{v}")


if __name__ == "__main__":
    main()
