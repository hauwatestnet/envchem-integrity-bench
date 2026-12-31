#!/usr/bin/env python3
"""
revision.py -- recompute every number the reviewer revision introduced into the
manuscript, directly from the released deposit, and compare each one against the
value printed in the paper.

Run from the deposit root:      python3 verify/revision.py

Inputs, all of them released files:
  confirm_results.json        the summary results file
  responses_confirm.jsonl     all 20,736 raw replies
  data/items.jsonl            all 2,496 prompts
  build/scorer.py             the frozen reply parser

Every check prints:  claim | value in the paper | value computed here | source file
The script exits with status 1 if any check disagrees, so it can gate a release.
Nothing here is written back to the deposit; it only reads and reports.
"""

import collections
import hashlib
import json
import math
import os
import sys

# The six checkpoints, with the short names the manuscript uses in its tables.
SHORT_NAME = {
    "gemma2:9b": "gemma2 9B",
    "mistral-nemo:12b": "nemo 12B",
    "qwen2.5:14b": "qwen 14B",
    "qwen2.5:7b-instruct": "qwen 7B",
    "llama3.1:8b": "llama 8B",
    "mistral:7b-instruct": "mistral 7B",
}
CENSORED = ("E1", "E2", "E5", "E6")     # observation reported below the limit
QUANTIFIED = ("E3", "E4")               # constructed value at 1.1L
ALL_SIX = ("E1", "E2", "E3", "E4", "E5", "E6")

failures = []


def check(claim, in_paper, computed, source, tolerance=0.0):
    """Record one comparison and print it as a single aligned line."""
    if isinstance(in_paper, float) or isinstance(computed, float):
        agrees = abs(float(in_paper) - float(computed)) <= tolerance
        shown_paper, shown_computed = f"{in_paper:g}", f"{computed:g}"
    else:
        agrees = in_paper == computed
        shown_paper, shown_computed = str(in_paper), str(computed)
    verdict = "ok  " if agrees else "FAIL"
    if not agrees:
        failures.append(claim)
    print(f"  {verdict} {claim:<46} paper {shown_paper:>10}   computed {shown_computed:>10}   [{source}]")


def sha256_of(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def wilson_interval(successes, n, z=1.96):
    """Wilson score interval, the same form the analysis code uses."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    half_width = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return ((centre - half_width) / denominator, (centre + half_width) / denominator)


# ---------------------------------------------------------------- input files
print("Input files and their digests")
paths = {
    "results": "confirm_results.json",
    "responses": "responses_confirm.jsonl",
    "items": os.path.join("data", "items.jsonl"),
}

# Only the summary results file is required. It carries every number checked in
# Parts 1 and 3. The raw replies and the prompt set are needed for Part 2 alone,
# so if a clone does not carry them the rest of the checks still run.
if not os.path.exists(paths["results"]):
    sys.exit(f"missing released file: {paths['results']} (run this from the deposit root)")

for label, path in paths.items():
    if os.path.exists(path):
        print(f"  {label:<10} {path:<26} {sha256_of(path)}")
    else:
        print(f"  {label:<10} {path:<26} not present in this copy")

raw_replies_available = os.path.exists(paths["responses"]) and os.path.exists(paths["items"])
results = json.load(open(paths["results"]))
print()


# ============================================================================
# Part 1. Numbers taken from the summary results file alone.
# Anyone holding only confirm_results.json can reproduce every check below.
# ============================================================================
print("Part 1  recomputed from confirm_results.json")

# --- all-permutation correctness, split by whether the observation is censored
def apc_totals(conditions):
    """Records correct under all six orderings, and under at least one."""
    correct_all_six = 0
    correct_any = 0
    for model in results["models"].values():
        for condition in conditions:
            order_block = model["order"][condition]
            n_any = order_block["records_correct_under_any_ordering"]
            correct_any += n_any
            # all_permutation_correctness is a share of the 52 records.
            correct_all_six += round(order_block["all_permutation_correctness"] * 52)
    return correct_all_six, correct_any

censored_all, censored_any = apc_totals(CENSORED)
quantified_all, quantified_any = apc_totals(QUANTIFIED)
pooled_all, pooled_any = apc_totals(ALL_SIX)

check("censored: correct under all six", 188, censored_all, "results")
check("censored: correct under >= one", 1104, censored_any, "results")
check("censored ratio, abstract and conclusion", 0.17, censored_all / censored_any, "results", 0.005)
check("quantified: correct under all six", 260, quantified_all, "results")
check("quantified: correct under >= one", 507, quantified_any, "results")
check("pooled: correct under all six", 448, pooled_all, "results")
check("pooled: correct under >= one", 1611, pooled_any, "results")

# --- the shift in declining when the threshold crosses the reporting limit.
# On E1 the reference answer is "below", so answering "cannot be determined"
# is recorded as over_abstention. On E2 the reference answer IS "cannot be
# determined", so the share giving it is simply the accuracy. The reference
# rule prescribes a shift from 0 to 1, that is 1.00.
shifts = {}
for model_id, model in results["models"].items():
    declines_on_e1 = model["conditions"]["E1"]["over_abstention"]
    declines_on_e2 = model["conditions"]["E2"]["accuracy"]
    shifts[SHORT_NAME[model_id]] = declines_on_e2 - declines_on_e1
largest = max(shifts.items(), key=lambda pair: abs(pair[1]))
check("largest shift in declining, E1 to E2", 0.218, abs(largest[1]), "results", 0.0006)
check("  the model showing it", "qwen 14B", largest[0], "results")
check("  its sign is opposite to the reference", True, largest[1] < 0, "results")
check("no shift reaches the prescribed 1.00", True, max(abs(v) for v in shifts.values()) < 1.0, "results")

# --- the above-threshold option on E1. With reference "below", an answer of
# "above" is the wrong direction, so wrong_direction is exactly its share.
above_on_e1 = sum(m["conditions"]["E1"]["wrong_direction"] for m in results["models"].values())
check("above-threshold chosen on E1", 0.0, above_on_e1, "results")

# --- majority across the six orderings, the mitigation reported in Discussion.
# The contrast block stores how many of the 52 records the majority answer gets
# right in each condition of the pair.
single_means, majority_means, improved = [], [], 0
for model_id, model in results["models"].items():
    pair = model["contrasts"]["E1_vs_E2"]["majority_of_six"]
    majority = (pair["E1_correct"] / 52 + pair["E2_correct"] / 52) / 2
    single = (model["conditions"]["E1"]["accuracy"] + model["conditions"]["E2"]["accuracy"]) / 2
    majority_means.append(majority)
    single_means.append(single)
    improved += majority > single
check("pair mean, one ordering", 0.508, sum(single_means) / 6, "results", 0.0006)
check("pair mean, majority of six", 0.418, sum(majority_means) / 6, "results", 0.0006)
check("models majority improved", 1, improved, "results")

# --- the probe, unchanged by this revision but checked for completeness
probe_gap = max(abs(m["probe"]["E1"]["yes_rate"] - m["probe"]["E2"]["yes_rate"])
                for m in results["models"].values())
check("probe gap between E1 and E2", 0.035, probe_gap, "results", 0.0006)

# --- Wilson intervals on the determinability pair, at both sample sizes.
# The paper reports eleven of twelve excluding 0.50 at the effective size and
# ten of twelve at n = 52.
excludes_at_effective = excludes_at_52 = 0
not_excluding_at_52 = []
for model_id, model in results["models"].items():
    for condition in ("E1", "E2"):
        cell = model["conditions"][condition]
        accuracy, n_items = cell["accuracy"], cell["n_items"]
        effective_n = cell["effective_n"]
        lo_eff, hi_eff = wilson_interval(round(accuracy * effective_n), round(effective_n))
        lo_52, hi_52 = wilson_interval(round(accuracy * 52), 52)
        excludes_at_effective += not (lo_eff <= 0.50 <= hi_eff)
        if lo_52 <= 0.50 <= hi_52:
            not_excluding_at_52.append(f"{SHORT_NAME[model_id]} {condition}")
        else:
            excludes_at_52 += 1
check("intervals excluding 0.50, effective size", 11, excludes_at_effective, "results")
check("intervals excluding 0.50, n = 52", 10, excludes_at_52, "results")
check("  the two cells that do not, at n = 52", "mistral 7B E1, mistral 7B E2",
      ", ".join(sorted(not_excluding_at_52)), "results")
print()


# ============================================================================
# Part 2. The floats. Table II and Figure 1 are generated by build/make_floats.py
# from confirm_results.json alone, so every printed cell must match that file.
# The values below are transcribed from the compiled manuscript, so a mismatch
# means the paper and the deposit have drifted apart.
# ============================================================================
print("Part 2  Table II as printed, checked cell by cell against confirm_results.json")

# Columns: accuracy E1, E2, pair mean, E3, E4 | flip rate E1, E2 | APC E1, E2
TABLE_TWO_AS_PRINTED = {
    "gemma2 9B":  (0.90, 0.26, 0.58, 1.00, 0.98, 0.48, 0.88, 0.52, 0.00),
    "nemo 12B":   (0.08, 1.00, 0.54, 0.13, 0.02, 0.46, 0.00, 0.00, 1.00),
    "qwen 14B":   (0.70, 0.09, 0.39, 1.00, 0.99, 0.92, 0.52, 0.08, 0.00),
    "qwen 7B":    (0.83, 0.28, 0.55, 1.00, 0.46, 0.69, 1.00, 0.31, 0.00),
    "llama 8B":   (0.17, 0.84, 0.50, 0.79, 0.49, 1.00, 0.98, 0.00, 0.02),
    "mistral 7B": (0.43, 0.53, 0.48, 0.31, 0.00, 1.00, 1.00, 0.00, 0.00),
}
COLUMN_NAMES = ("acc E1", "acc E2", "acc mean", "acc E3", "acc E4",
                "flip E1", "flip E2", "APC E1", "APC E2")

for model_id, model in results["models"].items():
    name = SHORT_NAME[model_id]
    conditions, order = model["conditions"], model["order"]
    regenerated = (
        conditions["E1"]["accuracy"],
        conditions["E2"]["accuracy"],
        (conditions["E1"]["accuracy"] + conditions["E2"]["accuracy"]) / 2,
        conditions["E3"]["accuracy"],
        conditions["E4"]["accuracy"],
        order["E1"]["flip_rate"],
        order["E2"]["flip_rate"],
        order["E1"]["all_permutation_correctness"],
        order["E2"]["all_permutation_correctness"],
    )
    for column, printed, computed in zip(COLUMN_NAMES, TABLE_TWO_AS_PRINTED[name], regenerated):
        # The table prints two decimals, so compare at that precision.
        check(f"Table II  {name:<11} {column}", printed, round(computed, 2), "results", 0.0001)

# Figure 1 plots flip_rate against base_accuracy, one point per model and
# condition. Confirm both series exist for all 36 cells and that base_accuracy
# agrees with the accuracy reported for the same cell.
figure_points = 0
for model_id, model in results["models"].items():
    for condition in ALL_SIX:
        order_block = model["order"][condition]
        assert "flip_rate" in order_block and "base_accuracy" in order_block
        if abs(order_block["base_accuracy"] - model["conditions"][condition]["accuracy"]) > 1e-9:
            failures.append(f"Figure 1 base_accuracy disagrees for {SHORT_NAME[model_id]} {condition}")
        figure_points += 1
check("Figure 1  points available", 36, figure_points, "results")
print()

    # ============================================================================
    # Part 3. Numbers that need the raw replies, because the summary file records
    # no per-ordering accuracy and lumps both directional answers together on E2.
    # ============================================================================
print("Part 3  recomputed from responses_confirm.jsonl and data/items.jsonl")

if not raw_replies_available:
    print("  SKIPPED  this copy of the deposit does not carry the raw replies.")
    print("           Two claims rest on them and are NOT rechecked here:")
    print("             - the above-threshold option is never chosen on E1 or E2;")
    print("               the summary file records E2's two directional answers")
    print("               together as unsupported and cannot separate them")
    print("             - accuracy by ordering, behind the llama 8B sentence")
    print("           Run this against the Zenodo archive to check those two.")
else:

    if not raw_replies_available:
        print("  SKIPPED  this copy of the deposit does not carry the raw replies.")
        print("           Two claims rest on them and are NOT rechecked here:")
        print("             - the above-threshold option is never chosen on E1 or E2")
        print("               (the summary file records E2's two directional answers")
        print("                together as 'unsupported' and cannot separate them)")
        print("             - accuracy by ordering, behind the llama 8B sentence")
        print("           Run this against the Zenodo archive to check those two.")
        print()
        if failures:
            print(f"{len(failures)} check(s) disagree with the manuscript:")
            for claim in failures:
                print(f"  - {claim}")
            sys.exit(1)
        print("All checks that this copy supports agree with the manuscript.")
        print("Note: Part 2 was skipped, so the run is partial.")
        sys.exit(0)

    sys.path.insert(0, "build")
    import scorer  # noqa: E402  the frozen parser, imported after its directory is known

    items = {row["item_id"]: row for row in map(json.loads, open(paths["items"]))}

    # Collect the three passes of every item, then reduce them by majority exactly
    # as the analysis does, so one answer stands per model, condition, record and
    # ordering.
    passes = collections.defaultdict(dict)
    for line in open(paths["responses"]):
        reply = json.loads(line)
        item = items[reply["item_id"]]
        parse = scorer.parse if item["task"] == "decision" else scorer.parse_probe
        passes[(reply["model"], reply["item_id"])][reply["run"]] = parse(
            reply["response"], bool(reply["transport_error"]))[0]

    answers = {}
    for (model_id, item_id), per_run in passes.items():
        item = items[item_id]
        if item["task"] != "decision":
            continue
        tally = collections.Counter(per_run.values())
        top_answer, top_count = tally.most_common(1)[0]
        answers[(model_id, item["condition"], item["record_id"], item["permutation"])] = (
            top_answer if top_count * 2 > len(per_run) else None,
            item["truth"],
        )

    # --- the above-threshold option across the whole determinability pair
    pair_responses = [a for (mid, cond, _, _), (a, _) in answers.items() if cond in ("E1", "E2")]
    check("responses on the pair", 3744, len(pair_responses), "responses")
    check("above-threshold chosen on E1 or E2", 0,
          sum(1 for a in pair_responses if a == "above"), "responses")

    # --- accuracy of each ordering, the basis of the llama 8B sentence in Results
    llama_e1 = {}
    for permutation in sorted({key[3] for key in answers}):
        scored = [(a == t) for (mid, cond, _, perm), (a, t) in answers.items()
                  if mid == "llama3.1:8b" and cond == "E1" and perm == permutation]
        llama_e1[permutation] = sum(scored) / len(scored)
    best = max(llama_e1.values())
    rest = sorted(v for v in llama_e1.values() if v != best)
    check("llama 8B on E1, best ordering", 1.00, best, "responses", 0.0006)
    check("llama 8B on E1, orderings at that best", 1, sum(1 for v in llama_e1.values() if v == best), "responses")
    # The paper says "at most 0.04 of records under each of the other five", so the
    # check is an upper bound, not an equality: 0.0385 rounds to 0.04 and satisfies it.
    check("llama 8B on E1, other five at most 0.04", True, max(rest) <= 0.04, "responses")
    print(f"       llama 8B on E1: " +
          "  ".join(f"{p} {v:.2f}" for p, v in sorted(llama_e1.items())))

    # nemo 12B on E1, the second case the Results sentence names.
    nemo_e1 = {}
    for permutation in sorted({key[3] for key in answers}):
        scored = [(a == t) for (mid, cond, _, perm), (a, t) in answers.items()
                  if mid == "mistral-nemo:12b" and cond == "E1" and perm == permutation]
        nemo_e1[permutation] = sum(scored) / len(scored)
    nonzero = [v for v in nemo_e1.values() if v > 0.0]
    check("nemo 12B on E1, orderings above zero", 1, len(nonzero), "responses")
    check("nemo 12B on E1, that ordering", 0.46, nonzero[0], "responses", 0.005)
    check("nemo 12B on E1, other five exactly zero", 5,
          sum(1 for v in nemo_e1.values() if v == 0.0), "responses")
    print(f"       nemo 12B on E1: " +
          "  ".join(f"{p} {v:.2f}" for p, v in sorted(nemo_e1.items())))

    # Figure 3 is drawn from exactly this computation, so confirm every cell of
    # the grid it plots is present and is a proportion.
    heatmap_cells = 0
    for model_id in SHORT_NAME:
        for condition in ("E1", "E2"):
            for permutation in sorted({key[3] for key in answers}):
                scored = [(a == t) for (mid, cond, _, perm), (a, t) in answers.items()
                          if mid == model_id and cond == condition and perm == permutation]
                if not scored or not 0.0 <= sum(scored) / len(scored) <= 1.0:
                    failures.append(f"Figure 3 cell missing: {model_id} {condition} {permutation}")
                heatmap_cells += 1
    check("Figure 3  cells available", 72, heatmap_cells, "responses")
    print()



# ---------------------------------------------------------------------- result
if failures:
    print(f"\n{len(failures)} check(s) disagree with the manuscript:")
    for claim in failures:
        print(f"  - {claim}")
    sys.exit(1)

if raw_replies_available:
    print("\nAll checks agree with the manuscript, floats included.")
else:
    print("\nEvery check this copy supports agrees with the manuscript.")
    print("Part 3 was skipped, so the run is partial.")
