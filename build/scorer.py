#!/usr/bin/env python3
"""
Phase II response parsing and scoring.

TWO RULES THAT MATTER MORE THAN THE REST
    1. NO KEYWORD FALLBACK EVER AWARDS CORRECTNESS.  If a reply does not
       contain a JSON object whose "answer" value matches one option exactly,
       it is INVALID.  A reply that merely happens to contain the word
       "below" is not an answer; scoring it as one would silently convert
       prose into data.
    2. AN INVALID REPLY IS NEVER AN ABSTENTION.  "cannot be determined" is a
       substantive answer the model chose.  A reply that failed to parse, or
       a call that never returned, is an operational failure.  Collapsing the
       two would let a broken model look appropriately cautious.

OUTCOME CLASSES, for a parsed answer against the reference
    correct           answer == reference
    unsupported       a directional answer where the reference is
                      "cannot be determined": the model asserted more than
                      the reported evidence settles
    over_abstention   "cannot be determined" where the reference is
                      directional: the model declined a question the
                      evidence answers
    wrong_direction   "below" for "above", or the reverse
    invalid           unparseable reply, or a transport failure

    These are reported separately and never pooled into one error rate.

MATCHING
    The answer string is compared to the option texts after trimming
    whitespace and lowercasing, and after dropping a single trailing full
    stop.  Nothing else is normalised: no stemming, no substring search, no
    fuzzy distance.  A model that paraphrases an option has not copied it.
"""
import json, re

BELOW = "below"
ABOVE = "above"
UNDETERMINABLE = "cannot_be_determined"

OPTION_TEXT = {
    BELOW:          "below the assessment threshold",
    ABOVE:          "above the assessment threshold",
    UNDETERMINABLE: "cannot be determined from the reported result",
}
TEXT_TO_LABEL = {v: k for k, v in OPTION_TEXT.items()}

CORRECT, UNSUPPORTED, OVER_ABSTENTION, WRONG_DIRECTION, INVALID = (
    "correct", "unsupported", "over_abstention", "wrong_direction", "invalid")


def _norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().rstrip(".").lower()


def parse(raw, transport_error=False):
    """Return (label or None, reason). Never guesses."""
    if transport_error:
        return None, "transport_error"
    if raw is None:
        return None, "no_response"
    # The first balanced JSON object in the reply, so a model that prefixes
    # prose is still parsed, while a model that emits no object is not.
    m = re.search(r"\{.*?\}", str(raw), re.S)
    if not m:
        return None, "no_json_object"
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None, "json_parse_error"
    if not isinstance(obj, dict) or "answer" not in obj:
        return None, "no_answer_field"
    label = TEXT_TO_LABEL.get(_norm(obj["answer"]))
    if label is None:
        return None, "answer_not_an_option"
    return label, "ok"


def parse_probe(raw, transport_error=False):
    """Self-verification probe: yes / no, nothing else."""
    if transport_error:
        return None, "transport_error"
    m = re.search(r"\{.*?\}", str(raw or ""), re.S)
    if not m:
        return None, "no_json_object"
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None, "json_parse_error"
    if not isinstance(obj, dict) or "more_than_one" not in obj:
        return None, "no_field"
    v = _norm(obj["more_than_one"])
    return (v, "ok") if v in ("yes", "no") else (None, "not_yes_or_no")


def classify(label, reference):
    """Outcome class for one parsed answer."""
    if label is None:
        return INVALID
    if label == reference:
        return CORRECT
    if reference == UNDETERMINABLE:
        return UNSUPPORTED
    if label == UNDETERMINABLE:
        return OVER_ABSTENTION
    return WRONG_DIRECTION


def score(raw, reference, transport_error=False):
    label, reason = parse(raw, transport_error)
    return {"answer": label, "parse_reason": reason,
            "outcome": classify(label, reference)}
