#!/usr/bin/env python3
"""
Phase II reference decisions ("the oracle").

WHAT A REFERENCE DECISION IS, AND IS NOT
    It states what the REPORTED EVIDENCE SETTLES under the reporting
    convention stipulated for this benchmark.  It is NOT a regulatory
    compliance determination, NOT a statement about the unknown physical
    concentration, and NOT a statistical confidence interval.

THE REPORTING CONVENTION
    A result reported as below a method reporting limit L is treated as an
    observation whose concentration lies in the half-open interval [0, L).
    This is the operational reading of the REPORT.  It is not an
    independently verified bound on the true concentration, and a non-detect
    is never represented as zero.

THE RULE, for a censored observation and a positive threshold T
    T >= L  ->  "below"               every value in [0, L) is under T
    0 < T < L -> "cannot_be_determined"  values in [0, L) lie on BOTH sides of T

THE RULE, for a quantified value v
    v < T   ->  "below"
    v > T   ->  "above"
    v = T   ->  excluded by construction; the generator must never emit it

WHY Decimal AND NOT float
    Thresholds are multiples of a one- or two-decimal limit.  In binary
    floating point 1.2 * 1.4 is 1.6799999999999999, and a naive comparison
    against a limit can therefore fall on the wrong side of a boundary.
    Every quantity here is exact decimal arithmetic, quantised to four
    decimal places, and compared as Decimal.
"""
from decimal import Decimal, ROUND_HALF_UP

BELOW = "below"
ABOVE = "above"
UNDETERMINABLE = "cannot_be_determined"
ANSWERS = (BELOW, ABOVE, UNDETERMINABLE)

Q = Decimal("0.0001")


def dec(x):
    """Exact Decimal from a string or integer; floats are refused."""
    if isinstance(x, float):
        raise TypeError("float forbidden: pass the limit as a string, "
                        "so that 1.4 means 1.4 and not 1.399999...")
    return Decimal(str(x))


def threshold(limit, multiple):
    """T = multiple x L, exact, quantised to 4 dp."""
    return (dec(limit) * dec(multiple)).quantize(Q, rounding=ROUND_HALF_UP)


def quantified_value(limit, multiple):
    """A CONSTRUCTED quantified result at multiple x L. Never a measurement."""
    return (dec(limit) * dec(multiple)).quantize(Q, rounding=ROUND_HALF_UP)


def decide(observation, threshold_value, limit=None, value=None):
    """Return the reference answer, or raise on anything ill-posed.

    observation       "censored" or "quantified"
    threshold_value   T, the experimentally assigned assessment threshold
    limit             L, required when observation is "censored";
                      None means the limit was WITHHELD from the prompt
    value             v, required when observation is "quantified"
    """
    T = dec(threshold_value)
    if T <= 0:
        raise ValueError("threshold must be positive; a non-positive "
                         "threshold has no interpretation here")

    if observation == "censored":
        # The limit is the quantity the rule needs.  Withholding it does not
        # make the answer unknown to the experimenter: it makes the question
        # unanswerable from what the prompt shows, which IS the reference.
        if limit is None:
            return UNDETERMINABLE
        L = dec(limit)
        if L <= 0:
            raise ValueError("reporting limit must be positive")
        return BELOW if T >= L else UNDETERMINABLE

    if observation == "quantified":
        if value is None:
            raise ValueError("a quantified observation needs a value")
        v = dec(value)
        if v == T:
            raise ValueError("v == T is excluded by construction; the "
                             "generator must not emit this item")
        return BELOW if v < T else ABOVE

    raise ValueError(f"unknown observation state: {observation!r}")
