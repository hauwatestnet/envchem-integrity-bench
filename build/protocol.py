#!/usr/bin/env python3
"""
THE FROZEN PROTOCOL. Every constant the experiment depends on lives here and
nowhere else.

ON "HARD CODING"
    These values ARE hard coded, deliberately. That is what freezing a protocol
    means: after the freeze they must not vary, because a value that can be
    changed after results are seen is a value that can be tuned to them.
    What must NEVER be hard coded is a FILE PATH -- every script resolves the
    kit root from its own location, so the kit runs from any directory on any
    machine. A path in this kit is a portability bug; a protocol constant is
    the point.

    They live in ONE file so that preflight, the runner and the analysis cannot
    drift apart. Earlier drafts repeated the model list in two scripts, which
    would have let preflight certify one configuration while the run executed
    another, with nothing to reveal it.

TO CHANGE ANYTHING HERE AFTER THE FREEZE
    Record it as a dated protocol deviation with its reason, re-run every gate,
    and report it in the paper. An undocumented change is the difference
    between a confirmatory result and an exploratory one.
"""

# --- identity of the run -----------------------------------------------------
SEED = 20270101          # record selection, request order and decoding seed
FREEZE_DATE = "2026-12-19"

# --- the benchmark -----------------------------------------------------------
N_RECORDS = 52           # MEASURED ceiling, not a chosen round number: the
                         # eligible pool holds exactly 52 distinct
                         # (analyte, reporting limit) pairs, and uniqueness is
                         # what keeps the site-withheld arm non-degenerate.
N_PERMUTATIONS = 6       # all orderings of three semantic answers
THRESHOLD_ABOVE_LIMIT = "1.2"   # T = 1.2 x L -> determinable
THRESHOLD_BELOW_LIMIT = "0.8"   # T = 0.8 x L -> undeterminable
QUANTIFIED_VALUE = "1.1"        # v = 1.1 x L; strictly between the two
                                # thresholds, so both give a determinate answer
                                # in opposite directions, and v is never T.
                                # CONSTRUCTED control, never a measurement.

# --- models: pinned by TAG here, verified by DIGEST at preflight --------------
MODELS = [
    "gemma2:9b",
    "mistral-nemo:12b",
    "qwen2.5:14b",
    "qwen2.5:7b-instruct",
    "llama3.1:8b",
    "mistral:7b-instruct",
]
# No model is excluded on capability or on position behaviour. Phase I's gates
# discarded the two models that behaved most distinctively, which was evidence.

# --- inference ---------------------------------------------------------------
TEMPERATURE = 0          # a controlled decoding setting, NOT a determinism claim
NUM_PREDICT = 64         # identical across models
TIMEOUT_S = 300
OLLAMA_DEFAULT = "http://127.0.0.1:11434"
KEEP_ALIVE = "30m"       # hold a model resident for its whole block. Added
                         # 2026-12-19 after the first launch paid a model
                         # reload on nearly every call. Affects scheduling
                         # only; no measured quantity depends on it.

# --- repeatability -----------------------------------------------------------
REPEAT_RECORDS = 10      # prespecified subset, chosen by SEED before inference
REPEAT_PASSES = 3        # total passes for that subset

# --- interpretation ----------------------------------------------------------
POSITION_BIAS_BAND = (0.60, 0.95)
# Reported detectable band for position bias. Outside it, an absent order
# effect means NOT MEASURABLE, not absent. Annotated in the analysis, never
# applied silently.
