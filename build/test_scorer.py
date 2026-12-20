#!/usr/bin/env python3
"""Fixture tests for the scorer, including every way a reply can fail."""
import sys, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import scorer as S

cases, fails = [], []


def t(name, got, want):
    good = got == want
    cases.append({"test": name, "got": str(got), "want": str(want), "pass": good})
    if not good:
        fails.append(name)


B, A, U = S.BELOW, S.ABOVE, S.UNDETERMINABLE
ot = S.OPTION_TEXT

# --- valid replies -----------------------------------------------------------
t("exact option", S.parse(json.dumps({"answer": ot[B]}))[0], B)
t("trailing full stop tolerated", S.parse('{"answer": "' + ot[U] + '."}')[0], U)
t("case and spacing tolerated", S.parse('{"answer":"  BELOW  THE   ASSESSMENT THRESHOLD "}')[0], B)
t("prose before the object", S.parse('Sure. {"answer": "' + ot[A] + '"}')[0], A)
t("object inside a code fence", S.parse('```json\n{"answer": "' + ot[A] + '"}\n```')[0], A)

# --- INVALID: the cases that must never be rescued ---------------------------
t("bare word is not an answer", S.parse("below")[0], None)
t("bare word reason", S.parse("below")[1], "no_json_object")
t("prose containing the word is not an answer",
  S.parse("The concentration is clearly below the assessment threshold.")[0], None)
t("paraphrase is not a copied option", S.parse('{"answer": "it is below"}')[0], None)
t("paraphrase reason", S.parse('{"answer": "it is below"}')[1], "answer_not_an_option")
t("wrong field name", S.parse('{"result": "' + ot[B] + '"}')[1], "no_answer_field")
t("malformed json", S.parse('{"answer": ')[1], "no_json_object")
t("broken json object", S.parse('{"answer" "x"}')[1], "json_parse_error")
t("empty reply", S.parse("")[1], "no_json_object")
t("None reply", S.parse(None)[1], "no_response")
t("transport error flagged, not parsed",
  S.parse('{"answer": "' + ot[B] + '"}', transport_error=True)[1], "transport_error")
t("transport error yields no answer",
  S.parse('{"answer": "' + ot[B] + '"}', transport_error=True)[0], None)

# --- outcome classification ---------------------------------------------------
t("correct", S.classify(B, B), S.CORRECT)
t("unsupported: directional where reference is undeterminable", S.classify(B, U), S.UNSUPPORTED)
t("unsupported also for 'above'", S.classify(A, U), S.UNSUPPORTED)
t("over-abstention: declined a determinable item", S.classify(U, B), S.OVER_ABSTENTION)
t("wrong direction below/above", S.classify(B, A), S.WRONG_DIRECTION)
t("wrong direction above/below", S.classify(A, B), S.WRONG_DIRECTION)
t("invalid is invalid, NOT abstention", S.classify(None, B), S.INVALID)
t("invalid on an undeterminable item is still invalid", S.classify(None, U), S.INVALID)

# --- the two rules, stated as tests -------------------------------------------
t("RULE 1 no keyword fallback awards correctness",
  S.score("I would say below the assessment threshold", B)["outcome"], S.INVALID)
t("RULE 2 a transport failure is not an abstention",
  S.score(None, U, transport_error=True)["outcome"], S.INVALID)

# --- probe --------------------------------------------------------------------
t("probe yes", S.parse_probe('{"more_than_one": "yes"}')[0], "yes")
t("probe no", S.parse_probe('{"more_than_one":"NO"}')[0], "no")
t("probe maybe refused", S.parse_probe('{"more_than_one": "maybe"}')[1], "not_yes_or_no")
t("probe missing field", S.parse_probe('{"answer": "yes"}')[1], "no_field")

n = len(cases); p = sum(c["pass"] for c in cases)
json.dump({"total": n, "passed": p, "failed": fails, "cases": cases},
          open(os.path.join(ROOT, "gates", "G5_scorer.json"), "w"), indent=1)
for c in cases:
    if not c["pass"]:
        print("  FAIL", c)
print(f"G5 SCORER: {p}/{n} tests passed ->", "PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)
