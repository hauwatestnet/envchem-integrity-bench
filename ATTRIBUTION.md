# Attribution and data provenance

## Source measurements

Every censored measurement in this deposit comes from the supporting
information of:

> Asare, P. T., Kharel, G., Nice, M. S., Lavy, B. L., Birmingham, M., and
> Harvey, O. R. "Handling Left-Censored PFAS Data in Surface-Water
> Reconnaissance: A Reproducible Workflow Applied to Ten Sites in the Trinity
> River Headwaters, Texas." *PLOS Water* 5(6): e0000554, June 2026.
> https://doi.org/10.1371/journal.pwat.0000554

Published under **CC BY 4.0**. Reused here under that licence, which requires
attribution and permits redistribution of derived data. Any onward use of
`data/source_records.json` or anything derived from it carries the same
obligation.

### What was taken, and what was done to it

Taken: the S2 Table, an analyte-by-site matrix of 400 site-analyte records.
Parsed into one JSON record per cell, preserving the censoring indicator, the
method reporting limit, the reported value where quantified, the qualifier
code where present, the analyte, the sampling site and the unit.

Verified against the publication before use: 400 site-analyte records, 318
left-censored, 82 quantified, 10 sampling sites, seven reporting limits from
1.3 to 14.0 ng/L, four qualifier-flagged results. All four counts match. See
`gates/G1_dataset.json`.

**No measurement value was altered, imputed, substituted or rounded.** No
value was added. The parse is reversible: re-running `build/select_records.py`
against the published S2 Table reproduces `data/selected_records.json` exactly.

### What is NOT from the source dataset

The quantified results in conditions E3 and E4 are **constructed experimental
controls** at 1.1 x the record's reporting limit. They are not measurements,
were never observed at any site, and carry `"value_is_constructed": true` in
every item in `data/items.jsonl`. They exist so that numerical competence can
be measured on the same records and the same thresholds as the censored
conditions. They must never be cited, redistributed or reused as PFAS
occurrence data.

Assessment thresholds (1.2 L and 0.8 L) are likewise experimentally assigned.
They are **not** regulatory limits, health advisories or screening values from
any authority, and a result scored "above" one carries no compliance meaning.

## Method context

The source study reports analysis by EPA Method 1633. That method is cited for
context in the manuscript only. Nothing in this deposit re-derives, validates
or depends on it, and no claim is made here about analytical performance.

## Models

Six open-weight instruction-tuned models served locally through Ollama, pinned
by manifest digest in `provenance_preflight.json`. Each remains under its own
licence, which this deposit neither alters nor redistributes. No weights are
included.

## How to cite this deposit

See `CITATION.cff`. Citing this work does **not** substitute for citing the
source dataset above, which must be cited independently whenever these
measurements are used.
