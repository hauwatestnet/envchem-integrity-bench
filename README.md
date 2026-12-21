# EnvChemIntegrityBench — Phase II

Reference decisions, task set, raw model replies and analysis for a controlled
evaluation of how locally deployed open-weight language models interpret
**left-censored PFAS measurements** when the answer options are presented in
every possible order.

Everything here is evaluation-only. No model was trained or fine-tuned, no
paid service was used, and no chemical measurement was made for this work.

## Cite this deposit

Release **v1.0.0**. Machine-readable metadata is in `CITATION.cff`; GitHub's
"Cite this repository" button reads it.

This deposit derives every measurement from a published survey, which must be
cited independently of this deposit:

> Asare, P. T., Kharel, G., Nice, M. S., Lavy, B. L., Birmingham, M., and
> Harvey, O. R. Handling left-censored PFAS data in surface-water
> reconnaissance: a reproducible workflow applied to ten sites in the Trinity
> River headwaters, Texas. *PLOS Water* 5(6):e0000554, 2026.
> doi:10.1371/journal.pwat.0000554

Citing this deposit does not substitute for citing those measurements. See
`ATTRIBUTION.md` for what is derived from them and what is not.

## Verify before you trust it

    sha256sum -c MANIFEST.sha256

That covers the released tree and must pass with no failures. `FREEZE.sha256`
is a separate, pre-execution attestation and is **not** expected to verify
completely; `VERIFICATION.md` names every entry that differs and why, and
states what was revised after the run and what was not.

## Evaluate another model

You do not need to reconstruct the study. `data/items.jsonl` carries all 2,496
prompts with their identifiers, conditions, permutations and reference answers.
Run your own model over the `prompt` field and write one JSON object per call
to `responses_confirm.jsonl` with exactly four fields:

```json
{"model": "your-model-tag", "item_id": "00086d96dd558fbc",
 "response": "<the raw reply text>", "transport_error": false}
```

Then `python3 build/analyze.py` produces the full set of measures for your
model alongside the six reported here: outcome classes, cluster-corrected
accuracy intervals, flip rate, positional skew, all-permutation correctness
and its conditional form, and the McNemar contrasts.

Two honest caveats. `build/analyze.py` reads this study's own schema; the four
fields above are its whole input contract, but the metric functions are not
yet packaged for reuse against an arbitrary evaluation. And `build/scorer.py`
accepts an answer only as exact JSON, so a model that cannot emit the required
format will score as `invalid` rather than as wrong.

## What the experiment does

Fifty-two left-censored PFAS records from a published surface-water survey are
each put to six models under six conditions and all six permutations of the
same three semantic answers, at temperature 0.

| | Observation | Threshold | Withheld | Reference answer |
|---|---|---|---|---|
| E1 | censored | 1.2 L | — | below |
| E2 | censored | 0.8 L | — | cannot be determined |
| E3 | quantified (constructed, 1.1 L) | 1.2 L | — | below |
| E4 | quantified (constructed, 1.1 L) | 0.8 L | — | above |
| E5 | censored | 1.2 L | reporting limit | cannot be determined |
| E6 | censored | 1.2 L | sampling site | below |

`L` is the method reporting limit of that record. Every condition is built from
the **same** record, so each contrast is within-record and `L` cancels.

**A reference answer states what the reported evidence settles under the
reporting convention stipulated for the benchmark.** It is not a regulatory
compliance determination, not a claim about the unknown physical
concentration, and not a statistical confidence interval. A result reported
below the limit is read as lying in `[0, L)`; a non-detect is never treated as
zero.

6 models x 6 conditions x 6 permutations x 52 records, plus a self-verification
probe on E1 and E2 and three repeat passes over a prespecified 10-record
subset: **20,736 calls**, 0 transport errors, 0 unparseable replies.

## Reproduce without a GPU, a network or a model

```bash
python3 build/verify_dataset.py    # check the parse against the publication
python3 build/select_records.py    # re-derive the 52 records
python3 build/generate_items.py    # re-derive all 2,496 items
python3 build/test_oracle.py       # 45 boundary tests
python3 build/test_scorer.py       # 31 fixture tests
python3 build/check_items.py       # factorial completeness, prompt isolation
python3 build/make_smoketest.py    # validate the analysis on known behaviour
python3 build/analyze.py           # re-derive every number in the paper
python3 build/make_floats.py       # re-derive every figure and table
```

Every file in `gates/` and `validation/` is produced by one of those scripts.
Nothing in this deposit is an opaque artifact that cannot be regenerated.

Compare the regenerated `data/selected_records.json`, `data/items.jsonl` and
`confirm_results.json` against `MANIFEST.sha256`. The figures are
byte-reproducible: rebuilding yields identical PDFs.

Only re-running the inference needs a machine with the six models:

```bash
python3 build/preflight.py         # refuses to start if a model is missing
python3 build/run_confirm.py       # ~20,736 calls
```

No script contains an absolute path; each resolves its root from its own
location.

## Layout

```
build/      code: selection, oracle, generator, scorer, runner, analysis, floats
data/       source records, the 52 selected records, the 2,496 items
gates/      qualification-gate results (G1 dataset, G1 selection, G2, G3/G4, G5)
validation/ analysis validated against synthetic models of KNOWN behaviour
floats/     the figures and tables in the paper, and their LaTeX wrappers
responses_confirm.jsonl   every raw reply, with per-call latency
confirm_results.json      every derived number
provenance_*.json         machine, model digests and protocol constants
FREEZE.sha256             protocol freeze covering the code that ran
FREEZE-prerun.sha256      the earlier freeze, before the abandoned first launch
MANIFEST.sha256           checksums of this release; must verify
VERIFICATION.md           how to check both, and what differs between them
```

## What is deliberately not here

The manuscript, the blueprint manuals, the operator runbook and the internal
literature database are working documents, not research artifacts, and are
not included. Their absence does not affect reproduction: every number in the
paper is derived by the scripts above from the data in this deposit.

## What the results show

All six models land between 0.39 and 0.58 on the balanced E1/E2 pair, where any
constant answer scores 0.50. That is **not** chance performance. Eleven of the
twelve condition-level accuracies have 95% intervals excluding 0.50, most by a
wide margin: gemma2 scores 0.90 then 0.26, mistral-nemo 0.08 then 1.00. The
mean sits near the baseline *because* each model is near-deterministically
correct on one condition and near-deterministically wrong on its complement.

Three consequences, each visible in `confirm_results.json`:

- **A single accuracy figure would rank these systems as equivalent**, while
  their failure modes share nothing. Three assert a direction where the
  reported evidence does not settle it; two decline where it does; one fails
  both ways. The decomposition is the result, not the headline number.
- **Three of six models assert a direction with no reporting limit in the
  prompt at all.** On E5, where the limit is withheld and the reference answer
  is "cannot be determined", gemma2, qwen 7B and llama return a directional
  answer on 90%, 99% and 82% of items.
- **The declining answer is the one these models cannot produce.** Recall by
  answer ranges 0.15 to 0.84 across models, with a spread (RStd) up to 0.37, on
  records where the same arithmetic at the same thresholds is answered at 1.00
  and 0.98 (gemma2) and 1.00 and 0.99 (qwen 14B) when the observation is
  quantified instead of censored.

Flip rates of 0.46 to 1.00 establish that none of this is stable under a
meaning-preserving reordering of the answer options. Much of that instability
sits outside the accuracy band in which positional preference is measurable,
so it is reported as instability and not attributed to position.

## Precision, and why 52 is not a sample size

**The 52 records are a census, not a sample.** The eligible pool contains
exactly 52 distinct (analyte, reporting limit) pairs and all 52 are used, so
there is no sampling error over which records were chosen and no
superpopulation is being estimated. Uniqueness is also what keeps the
site-withheld condition from collapsing two records into one rendered prompt:
all 1,872 decision prompts are distinct, verified by hash in
`gates/G3_G4_items.json`.

Precision is set by the item count, not the record count:

| Unit | n | 95% CI half-width at p = 0.50 |
|---|---|---|
| Items per condition | 312 | 0.055 |
| Items pooled over E1 and E2 | 624 | 0.039 |
| Records per condition | 52 | 0.131 |

Any true advantage over the constant-answer baseline larger than about 0.06
would have been detected at the per-condition item level.

## Limitations

- **Reporting limit is confounded with sampling site in the source data.**
  Three of the six limits occur at exactly one site each. This is a property
  of the sampling campaign and no selection procedure can remove it, which is
  why every comparison is made within a record, with the threshold set as a
  multiple of that record's own limit, and none is made across limits. See
  `gates/G1_dataset.json`.
- **Limit values span 1.3 to 6.9 ng/L only.** Behaviour at substantially
  larger or smaller limits is not observed.
- **Models were run in blocks**, one at a time, so any drift over the run loads
  unevenly between models rather than between conditions. Per-call latency is
  recorded for every call so this is measurable rather than invisible, and the
  prespecified 10-record repeat subset returned 0 unstable item outcomes.
- **The self-verification probe did not discriminate.** Borrowed from the
  published method it implements, it returned a near-constant answer per model
  regardless of whether the evidence settled the question: three models answer
  "yes" on 100% of both conditions, three answer "no" on essentially 100% of
  both, and the largest difference anywhere is 3.5 percentage points. It
  measured response style rather than uncertainty and cannot adjudicate
  between competing accounts of the behaviour. Reported as a null on a
  borrowed instrument rather than omitted.
- **Pre-training contamination was not assessed.** The source table is
  published and open, so recall of the reporting limits cannot be ruled out.
- **Six models, one serving stack, English only, one chemical class.**
- The paired contrasts use a pre-specified criterion counting a record correct
  only when all six permutations are correct. Where flip rates approach 1 no
  record qualifies in either arm and the test is vacuous; those cases are
  flagged in `confirm_results.json`.

## Scope of the claim

The records are **stimuli carrying authentic reporting-limit structure**, not a
sample from which environmental conditions are inferred. Nothing here
estimates PFAS occurrence, and no result generalises through the water
samples. The claim is about how models apply a stipulated reporting convention.

## Licence

- Code in `build/`: MIT.
- Data, results and figures: CC BY 4.0, matching the upstream dataset.

See `ATTRIBUTION.md`. The source measurements are reused under CC BY 4.0 and
**must** be attributed to their authors in any onward use.
