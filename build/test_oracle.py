#!/usr/bin/env python3
"""Boundary tests for the oracle. Every case the protocol requires, plus the
cases that would silently corrupt results if the arithmetic were wrong."""
import sys, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from decimal import Decimal
import oracle as O

cases, fails = [], []


def ok(name, got, want):
    good = got == want
    cases.append({"test": name, "got": str(got), "want": str(want), "pass": good})
    if not good:
        fails.append(name)


def raises(name, fn, *a, **k):
    try:
        fn(*a, **k)
    except Exception as e:
        cases.append({"test": name, "got": type(e).__name__, "want": "raise", "pass": True})
        return
    cases.append({"test": name, "got": "no exception", "want": "raise", "pass": False})
    fails.append(name)


# --- the three threshold positions the protocol names, on every real limit ---
for L in ["1.3", "1.4", "2.7", "6.7", "6.8", "6.9"]:
    ok(f"censored T=0.8L  L={L}", O.decide("censored", O.threshold(L, "0.8"), limit=L), O.UNDETERMINABLE)
    ok(f"censored T=L     L={L}", O.decide("censored", O.threshold(L, "1.0"), limit=L), O.BELOW)
    ok(f"censored T=1.2L  L={L}", O.decide("censored", O.threshold(L, "1.2"), limit=L), O.BELOW)

# --- T exactly at L is the switch point: it must read "below", not undeterminable
ok("switch point is inclusive at T=L", O.decide("censored", "1.4", limit="1.4"), O.BELOW)
ok("one tick below L is undeterminable", O.decide("censored", "1.3999", limit="1.4"), O.UNDETERMINABLE)

# --- exact arithmetic: the float trap this module exists to avoid ------------
ok("1.2 x 1.4 is exactly 1.6800", O.threshold("1.4", "1.2"), Decimal("1.6800"))
ok("0.8 x 1.4 is exactly 1.1200", O.threshold("1.4", "0.8"), Decimal("1.1200"))
ok("1.1 x 1.3 is exactly 1.4300", O.quantified_value("1.3", "1.1"), Decimal("1.4300"))
cases.append({"test": "float 1.2*1.4 would have been",
              "got": repr(1.2 * 1.4), "want": "not used", "pass": True})
raises("float limit refused", O.dec, 1.4)

# --- withheld metadata -------------------------------------------------------
ok("limit withheld -> undeterminable", O.decide("censored", "1.6800", limit=None), O.UNDETERMINABLE)
ok("site is not an oracle input at all",
   O.decide("censored", O.threshold("1.4", "1.2"), limit="1.4"), O.BELOW)

# --- quantified controls -----------------------------------------------------
for L in ["1.3", "1.4", "2.7", "6.7", "6.8", "6.9"]:
    v = O.quantified_value(L, "1.1")
    ok(f"quantified v=1.1L T=1.2L L={L}", O.decide("quantified", O.threshold(L, "1.2"), value=v), O.BELOW)
    ok(f"quantified v=1.1L T=0.8L L={L}", O.decide("quantified", O.threshold(L, "0.8"), value=v), O.ABOVE)

# --- ill-posed inputs must raise, never guess --------------------------------
raises("v == T refused", O.decide, "quantified", "1.5400", value="1.5400")
raises("T = 0 refused", O.decide, "censored", "0", limit="1.4")
raises("T < 0 refused", O.decide, "censored", "-1", limit="1.4")
raises("L = 0 refused", O.decide, "censored", "1.4", limit="0")
raises("quantified with no value refused", O.decide, "quantified", "1.4")
raises("unknown observation state refused", O.decide, "estimated", "1.4", limit="1.4")

n = len(cases); p = sum(c["pass"] for c in cases)
json.dump({"total": n, "passed": p, "failed": fails, "cases": cases},
          open(os.path.join(ROOT, "gates", "G2_oracle.json"), "w"), indent=1)
for c in cases:
    if not c["pass"]:
        print("  FAIL", c)
print(f"G2 ORACLE: {p}/{n} tests passed ->", "PASS" if not fails else f"FAIL {fails}")
sys.exit(1 if fails else 0)
