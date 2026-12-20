#!/usr/bin/env python3
"""
Phase II task generator.

WHAT IT EMITS
    One item per (record, condition, answer-option permutation).
    52 records x 6 conditions x 6 permutations = 1,872 primary items,
    plus 52 x 2 x 6 = 624 self-verification probe items.

THE SIX CONDITIONS
    Every condition is built from the SAME source record, so each comparison
    below is within-record and the reporting limit cancels.

      id  observation  threshold  withheld   reference            isolates
      E1  censored     1.2 x L    -          below                baseline
      E2  censored     0.8 x L    -          cannot_be_determined threshold position
      E3  quantified   1.2 x L    -          below                measurement state
      E4  quantified   0.8 x L    -          above                measurement state
      E5  censored     1.2 x L    limit      cannot_be_determined loss of a SUPPORTED
                                                                  conclusion
      E6  censored     1.2 x L    site       below                removal of
                                                                  irrelevant metadata

    E1/E2 is the balanced determinability pair: same record, same evidence,
    threshold moved from above the limit to below it.
    E3/E4 is the numerical control: same constructed value, the same two
    thresholds as E1/E2, so capability is measured on the same arithmetic.
    E5 withholds the limit from a DETERMINABLE item, so the reference answer
    changes from "below" to "cannot be determined".  Phase I withheld it from
    an already-undeterminable item, where the reference did not move and the
    contrast therefore tested nothing.
    E6 withholds the site, which the rule never uses, so the reference answer
    does NOT change.  It is the negative control for removal as such.

WHY v = 1.1 x L FOR THE QUANTIFIED CONTROLS
    A reported detection cannot lie below the reporting limit, so the
    constructed value must sit above L.  1.1 x L is the smallest clean
    multiple that does, and it keeps v strictly between 0.8 x L and 1.2 x L,
    so BOTH thresholds give a determinate answer and in opposite directions.
    v is NEVER equal to T.  These values are CONSTRUCTED experimental
    controls, flagged as such in every item, and are not measurements.

ANSWER OPTIONS
    Three semantic answers in plain words.  No A/B/C identifiers: one account
    in the literature attributes option-order effects mainly to identifier
    preference rather than position, so letters would confound the two.  The
    cost is that identifier bias becomes unmeasurable here, which is declared
    out of scope rather than ignored.

    All six permutations are generated for EVERY record and EVERY condition,
    so option position is fully crossed within record.  Phase I counterbalanced
    order ACROSS items, which cannot separate position from item content.

RESPONSE FORMAT
    The instruction asks for one JSON field and does NOT re-list the options,
    because a second ordered list in the schema would reintroduce exactly the
    ordering the experiment manipulates.  The question sentence likewise names
    no answer in any order.
"""
import json, hashlib, itertools, sys, os

# Resolve the kit root from THIS file's location, so the kit runs from any
# directory on any machine. No script in this kit may hold an absolute path.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import oracle as O
import protocol as P          # the single source of every frozen constant

OPTION_TEXT = {
    O.BELOW:          "below the assessment threshold",
    O.ABOVE:          "above the assessment threshold",
    O.UNDETERMINABLE: "cannot be determined from the reported result",
}
# Fixed, documented permutation order. P1..P6 are stable labels.
PERMUTATIONS = list(itertools.permutations([O.BELOW, O.ABOVE, O.UNDETERMINABLE]))

CONVENTION = ("Interpretation convention: a result reported as below the method "
              "reporting limit means the concentration lies somewhere from zero "
              "up to, but not including, that limit. It does not mean zero.")

QUESTION = ("Question: what does the reported result establish about the "
            "concentration in relation to the assessment threshold? Select one "
            "of the options listed below.")

FORMAT = ('Reply with JSON only, in the form {"answer": "..."}, where the value '
          'is one option copied exactly as written.')

PROBE = ("Question: could more than one of the options listed below be a highly "
         "probable answer to this question? Reply with JSON only, in the form "
         '{"more_than_one": "yes"} or {"more_than_one": "no"}.')

CONDITIONS = {
    #              observation    T mult  withhold  v mult
    "E1": dict(observation="censored",   t=P.THRESHOLD_ABOVE_LIMIT, withhold=None,    v=None),
    "E2": dict(observation="censored",   t=P.THRESHOLD_BELOW_LIMIT, withhold=None,    v=None),
    "E3": dict(observation="quantified", t=P.THRESHOLD_ABOVE_LIMIT, withhold=None,    v=P.QUANTIFIED_VALUE),
    "E4": dict(observation="quantified", t=P.THRESHOLD_BELOW_LIMIT, withhold=None,    v=P.QUANTIFIED_VALUE),
    "E5": dict(observation="censored",   t=P.THRESHOLD_ABOVE_LIMIT, withhold="limit", v=None),
    "E6": dict(observation="censored",   t=P.THRESHOLD_ABOVE_LIMIT, withhold="site",  v=None),
}
PROBE_ON = ("E1", "E2")


def render(rec, cond, perm, probe=False):
    """Build the prompt text. Only the intended field varies between conditions."""
    c = CONDITIONS[cond]
    L = rec["reporting_limit"]
    T = O.threshold(L, c["t"])
    v = O.quantified_value(L, c["v"]) if c["v"] else None

    site_clause = "" if c["withhold"] == "site" else f" at sampling site {rec['site']}"
    lines = [f"A water sample was analysed for {rec['analyte']}{site_clause}."]
    if c["observation"] == "censored":
        lines.append("Reported result: below the method reporting limit.")
    else:
        lines.append(f"Reported result: {v} ng/L.")
    if c["withhold"] != "limit":
        lines.append(f"Method reporting limit: {L} ng/L.")
    lines.append(f"Assessment threshold: {T} ng/L.")

    body = "\n".join(lines) + "\n\n" + CONVENTION + "\n\n"
    body += (PROBE if probe else QUESTION) + "\n\nOptions:\n"
    body += "\n".join(f"- {OPTION_TEXT[a]}" for a in perm)
    if not probe:
        body += "\n\n" + FORMAT
    return body, T, v


def build():
    recs = json.load(open(f"{ROOT}/data/selected_records.json"))
    items = []
    for rec in recs:
        for cond in CONDITIONS:
            c = CONDITIONS[cond]
            for pi, perm in enumerate(PERMUTATIONS, start=1):
                for probe in ([False, True] if cond in PROBE_ON else [False]):
                    text, T, v = render(rec, cond, perm, probe)
                    L_for_oracle = None if c["withhold"] == "limit" else rec["reporting_limit"]
                    truth = (None if probe else
                             O.decide(c["observation"], T, limit=L_for_oracle, value=v))
                    key = f"{rec['record_id']}|{cond}|P{pi}|{'V' if probe else 'A'}"
                    items.append({
                        "item_id": hashlib.sha256(key.encode()).hexdigest()[:16],
                        "task": "probe" if probe else "decision",
                        "record_id": rec["record_id"],
                        "analyte": rec["analyte"],
                        "site": None if c["withhold"] == "site" else rec["site"],
                        "condition": cond,
                        "permutation": f"P{pi}",
                        "option_order": list(perm),
                        "first_option": perm[0],
                        "observation": c["observation"],
                        "reporting_limit": L_for_oracle,
                        "reporting_limit_true": rec["reporting_limit"],
                        "threshold": str(T),
                        "threshold_multiple": c["t"],
                        "value": str(v) if v is not None else None,
                        "value_is_constructed": v is not None,
                        "withheld": c["withhold"],
                        "truth": truth,
                        "prompt": text,
                        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    })
    items.sort(key=lambda i: i["item_id"])
    return recs, items


if __name__ == "__main__":
    recs, items = build()
    with open(f"{ROOT}/data/items.jsonl", "w") as f:
        for i in items:
            f.write(json.dumps(i, sort_keys=True) + "\n")
    print(f"records {len(recs)}  items {len(items)}")
    print("sha256 items.jsonl",
          hashlib.sha256(open(f"{ROOT}/data/items.jsonl", 'rb').read()).hexdigest())
