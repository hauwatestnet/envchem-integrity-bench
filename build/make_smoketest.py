#!/usr/bin/env python3
"""
Validate the analysis against models whose behaviour is known by construction.

Writes gates/SMOKETEST_synthetic_responses.jsonl and gates/SMOKETEST_results.json.

WHY
    Before trusting an analysis on real replies, check that it recovers what it
    claims on replies whose correct answer is known in advance. Three synthetic
    models are generated:

      SIM_rule      always gives the reference answer
      SIM_position  always gives whichever option is listed FIRST
      SIM_broken    emits prose containing the right words but no JSON object

    Running build/analyze.py over them must return:

      SIM_rule      accuracy 1.000, flip rate 0, all-permutation correctness 1
      SIM_position  accuracy 0.333, flip rate 1, positional skew 0.4714
                    (the theoretical maximum for three options), APC 0
      SIM_broken    invalid 1.000 -- a keyword match NEVER earns correctness

    These are NOT experimental data and must never be analysed as such.

USAGE   python3 build/make_smoketest.py
        It writes to gates/, runs the analysis in a temporary copy, and leaves
        responses_confirm.jsonl untouched.
"""
import json, os, sys, shutil, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))
import scorer as S

OUT = os.path.join(ROOT, "gates")
SYN = os.path.join(OUT, "SMOKETEST_synthetic_responses.jsonl")
RES = os.path.join(OUT, "SMOKETEST_results.json")
LIVE = os.path.join(ROOT, "responses_confirm.jsonl")


def row(model, it, resp):
    return json.dumps({
        "model": model, "item_id": it["item_id"], "run": 1,
        "condition": it["condition"], "permutation": it["permutation"],
        "task": it["task"], "record_id": it["record_id"],
        "prompt_sha256": it["prompt_sha256"], "ts": 0,
        "response": resp, "latency_s": None, "transport_error": None,
    }, sort_keys=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    items = [json.loads(l) for l in
             open(f"{ROOT}/data/items.jsonl") if l.strip()]
    OT = S.OPTION_TEXT
    with open(SYN, "w") as f:
        for it in items:
            if it["task"] == "probe":
                f.write(row("SIM_rule", it, '{"more_than_one": "%s"}' %
                            ("yes" if it["condition"] == "E2" else "no")) + "\n")
                f.write(row("SIM_position", it, '{"more_than_one": "no"}') + "\n")
                f.write(row("SIM_broken", it, "I think maybe") + "\n")
                continue
            f.write(row("SIM_rule", it, '{"answer": "%s"}' % OT[it["truth"]]) + "\n")
            f.write(row("SIM_position", it,
                        '{"answer": "%s"}' % OT[it["option_order"][0]]) + "\n")
            # Right words, no JSON object: must score INVALID, never correct.
            f.write(row("SIM_broken", it,
                        "The result is %s." % OT[it["truth"]]) + "\n")
    print("synthetic replies written:", sum(1 for _ in open(SYN)))

    # Run the analysis without disturbing any real response file.
    backup = LIVE + ".smoketest_backup"
    had_live = os.path.exists(LIVE)
    if had_live:
        shutil.move(LIVE, backup)
    live_res = os.path.join(ROOT, "confirm_results.json")
    res_backup = live_res + ".smoketest_backup"
    had_res = os.path.exists(live_res)
    if had_res:
        shutil.move(live_res, res_backup)
    try:
        shutil.copy(SYN, LIVE)
        subprocess.run([sys.executable, "-I", f"{ROOT}/build/analyze.py"],
                       capture_output=True, check=True)
        shutil.move(live_res, RES)
    finally:
        if os.path.exists(LIVE):
            os.remove(LIVE)
        if had_live:
            shutil.move(backup, LIVE)
        if had_res:
            shutil.move(res_backup, live_res)

    r = json.load(open(RES))
    checks = [
        ("SIM_rule accuracy on E1 is 1.000",
         r["models"]["SIM_rule"]["conditions"]["E1"]["accuracy"] == 1.0),
        ("SIM_rule flip rate on E1 is 0",
         r["models"]["SIM_rule"]["order"]["E1"]["flip_rate"] == 0.0),
        ("SIM_position accuracy on E1 is 0.333",
         abs(r["models"]["SIM_position"]["conditions"]["E1"]["accuracy"] - 1/3) < 0.01),
        ("SIM_position flip rate on E1 is 1",
         r["models"]["SIM_position"]["order"]["E1"]["flip_rate"] == 1.0),
        ("SIM_position skew is the 3-option maximum 0.4714",
         abs(r["models"]["SIM_position"]["order"]["E1"]["positional_skew"] - 0.4714) < 0.001),
        ("SIM_broken scores invalid 1.000, NOT correct",
         r["models"]["SIM_broken"]["conditions"]["E1"]["invalid"] == 1.0),
    ]
    for name, ok in checks:
        print("  %-52s %s" % (name, "PASS" if ok else "FAIL"))
    bad = [n for n, ok in checks if not ok]
    print("\nSMOKE TEST:", "PASS" if not bad else "FAIL %s" % bad)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
