# Analysis validation

These two files are NOT experimental data. They are replies synthesised from
three models whose behaviour is known by construction: a perfect rule
follower, a pure first-option follower, and one that emits prose containing
the right words but no parseable answer.

Running `build/analyze.py` over them must recover, respectively: accuracy
1.000 with flip rate 0 and all-permutation correctness 1; accuracy 0.333 with
flip rate 1 and positional skew 0.4714, the theoretical maximum for three
options; and invalid 1.000, because a keyword match never earns correctness.

They exist so a reader can check that the analysis measures what it claims
before trusting it on the real replies.
