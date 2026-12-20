#!/usr/bin/env python3
"""
Phase II confirmatory execution.

WHAT IT DOES
    Sends every item to every model exactly once, in a seeded random order,
    and appends each raw reply to a JSONL file as it arrives.  Optionally
    repeats a PRESPECIFIED subset of records so that run-to-run instability
    can be measured SEPARATELY from the permutation effect.

    Nothing is scored here.  Scoring is a separate step on the stored replies,
    so the analysis can be re-run without touching a model.

WHY THE ORDER IS RANDOMISED, AND ONLY WITHIN A MODEL
    If items were sent grouped by condition, any drift in the server over the
    run would land unevenly across conditions and look like a condition
    effect.  A seeded shuffle spreads drift evenly and stays reproducible.
    That purpose needs shuffling only WITHIN a model.

    PROTOCOL DEVIATION, 2026-12-19, recorded rather than made quietly.
    The first version of this script shuffled the whole cross product of
    models and items, so consecutive calls hit different models.  With models
    of 4.4 to 9.0 GB against 8.15 GB of VRAM the server evicted and reloaded a
    model on nearly every call: 19 calls in 14 minutes, a median gap near 50 s
    against Phase I's 0.185 to 1.509 s, 17 of 18 consecutive pairs changing
    model, and nothing left resident.  Models are now processed one at a time,
    with that model's items shuffled.  Nothing the freeze fixes has changed --
    records, conditions, permutations, primary outcome, exclusion rules and
    metrics are untouched -- and replies already stored stay valid, because
    resume keys on (model, item_id, run) and item identity does not depend on
    call order.

    THE COST, STATED: with models run in blocks, drift over the whole run
    loads unevenly BETWEEN models rather than between conditions.  Per-call
    latency is therefore recorded for every call, so drift is measurable
    rather than invisible.  Phase I used the same block structure.

WHY THERE IS NO RETRY
    A retry would make one item's answer depend on how many times it was
    asked.  A failed call is recorded as a transport error and counted; it is
    never silently replaced by a second attempt, and never scored as an
    abstention.

WHY REPEATS ARE A SEPARATE PASS, NOT THREE RUNS OF EVERYTHING
    Phase I ran every task three times and found zero of 5,760 item outcomes
    without a majority at temperature 0.  Triplicating everything again would
    spend two thirds of the budget confirming that.  Instead the full set runs
    once and a prespecified subset runs three times, which measures the same
    quantity.  THE CONSEQUENCE IS STATED IN THE METHODS: all-permutation
    correctness on the non-repeated records rests on the Phase I stability
    result, and that is a limitation, not an assumption to leave unsaid.

USAGE
    python3 run_confirm.py --plan                 # count calls, write nothing
    python3 run_confirm.py --models gemma2:9b     # one model
    python3 run_confirm.py                        # the whole frozen run
"""
import json, argparse, random, time, os, sys, hashlib, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import protocol as P          # the single source of every frozen constant

OLLAMA = os.environ.get("OLLAMA_HOST", P.OLLAMA_DEFAULT)
MODELS = P.MODELS
SEED = P.SEED
TEMPERATURE = P.TEMPERATURE
NUM_PREDICT = P.NUM_PREDICT
TIMEOUT_S = P.TIMEOUT_S
REPEAT_RECORDS = P.REPEAT_RECORDS
REPEAT_PASSES = P.REPEAT_PASSES
KEEP_ALIVE = P.KEEP_ALIVE


def load_items():
    with open(os.path.join(ROOT, "data", "items.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]


def repeat_subset(items):
    """A prespecified, seeded subset of RECORDS, chosen before any inference."""
    recs = sorted(set(i["record_id"] for i in items))
    return set(random.Random(SEED).sample(recs, REPEAT_RECORDS))


def build_schedule(items, models):
    """Calls grouped BY MODEL, shuffled within each model.

    Grouping keeps one model resident for its whole block instead of forcing a
    reload per call. Shuffling inside the block keeps each item's position
    random with respect to condition and permutation, which is what the
    pre-registration's randomisation is for.
    """
    subset = repeat_subset(items)
    calls = []
    for mi, m in enumerate(models):
        block = []
        for it in items:
            passes = REPEAT_PASSES if it["record_id"] in subset else 1
            for run in range(1, passes + 1):
                block.append((m, it["item_id"], run))
        # A different stream per model, so blocks are not identical orders.
        random.Random(SEED + 1 + mi).shuffle(block)
        calls += block
    return calls, subset


def ask(model, prompt):
    """One single-turn request. No history, no tools, no retrieval."""
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        # Hold the model in memory across its block. Without this the server
        # may evict it during a pause and the next call pays a reload.
        "keep_alive": KEEP_ALIVE,
        "options": {"temperature": TEMPERATURE, "seed": SEED,
                    "num_predict": NUM_PREDICT},
    }
    req = urllib.request.Request(
        f"{OLLAMA}/api/generate", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        body = json.loads(r.read())
    return body.get("response"), round(time.time() - t0, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true",
                    help="report the call count and write nothing")
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--out", default=os.path.join(ROOT, "responses_confirm.jsonl"))
    a = ap.parse_args()

    items = load_items()
    by_id = {i["item_id"]: i for i in items}
    calls, subset = build_schedule(items, a.models)

    dec = sum(1 for i in items if i["task"] == "decision")
    prb = len(items) - dec
    print(f"records            {len(set(i['record_id'] for i in items))}")
    print(f"decision items     {dec}")
    print(f"probe items        {prb}")
    print(f"models             {len(a.models)}")
    print(f"repeat records     {REPEAT_RECORDS} x {REPEAT_PASSES} passes")
    print(f"TOTAL CALLS        {len(calls)}")
    if a.plan:
        print("\n--plan: nothing executed, nothing written.")
        return

    # Resume safely: an interrupted run must not re-ask an answered item.
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for l in f:
                try:
                    r = json.loads(l)
                    done.add((r["model"], r["item_id"], r["run"]))
                except Exception:
                    pass
        print(f"resuming: {len(done)} calls already stored")

    t0 = time.time()
    errors = 0
    lat = []
    current_model = None
    with open(a.out, "a") as out:
        for n, (model, item_id, run) in enumerate(calls, 1):
            if (model, item_id, run) in done:
                continue
            it = by_id[item_id]
            rec = {"model": model, "item_id": item_id, "run": run,
                   "condition": it["condition"], "permutation": it["permutation"],
                   "task": it["task"], "record_id": it["record_id"],
                   "prompt_sha256": it["prompt_sha256"], "ts": time.time()}
            try:
                rec["response"], rec["latency_s"] = ask(model, it["prompt"])
                rec["transport_error"] = None
            except Exception as e:
                rec["response"] = None
                rec["latency_s"] = None
                rec["transport_error"] = f"{type(e).__name__}: {e}"
                errors += 1
            lat.append(rec["latency_s"] or 0.0)
            out.write(json.dumps(rec, sort_keys=True) + "\n")
            out.flush()                      # survive an interrupted run
            # Announce each model block, so a stall is attributable on sight.
            if model != current_model:
                current_model = model
                print(f"\n--- {model} ---", flush=True)
            # Report from the first 25 calls, not the first 250: a scheduling
            # fault must show in the first minute, not after four hours. That
            # is why the first launch ran 14 minutes before anyone noticed.
            if n <= 25 or n % 250 == 0:
                el = (time.time() - t0) / 60
                recent = [x for x in lat[-50:] if x]
                med = sorted(recent)[len(recent) // 2] if recent else 0.0
                left = (len(calls) - n) * med / 3600
                print(f"  {n}/{len(calls)}  {el:.1f} min  "
                      f"median {med:.2f} s/call  ~{left:.1f} h left  "
                      f"{errors} transport errors", flush=True)

    print(f"\ndone in {(time.time()-t0)/60:.1f} min, {errors} transport errors")
    print("sha256 responses:",
          hashlib.sha256(open(a.out, 'rb').read()).hexdigest())


if __name__ == "__main__":
    main()
