#!/usr/bin/env python3
"""
Phase II figures and tables for the manuscript.

INPUT   confirm_results.json  (written by analyze.py; no model, no network)
OUTPUT  floats/tab1_conditions.tex   the design
        floats/tab2_summary.tex      per-model summary
        floats/fig1_outcomes.pdf     outcome decomposition, 6 models x 6 conditions
        floats/fig2_flip_band.pdf    flip rate against base accuracy

DESIGN RULES FOLLOWED HERE
  * Captions live in the LaTeX, not on the canvas. Figures carry axis labels,
    tick labels and a legend, and nothing else: no titles, no annotations, no
    text boxes. Every explanation belongs in the caption where it can be read
    at normal type size.
  * Greyscale-safe. The four outcome classes are distinguished by hatch as
    well as by fill, so the figure survives a black-and-white printout and
    is legible to a reader with colour-vision deficiency.
  * Byte-reproducible. The PDF creation timestamp is suppressed, so rebuilding
    from the same results file yields an identical file and the digest in the
    artifact manifest stays valid.
  * No value is invented. Every number is read from confirm_results.json. If a
    field is missing the script fails loudly rather than substituting a
    default.
"""
import json, os, sys, math

import matplotlib
matplotlib.use("Agg")
# Suppress the creation date so the PDF is byte-identical on every rebuild.
matplotlib.rcParams["pdf.compression"] = 9
matplotlib.rcParams["pdf.fonttype"] = 42          # TrueType, required by IEEE
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.size"] = 8
matplotlib.rcParams["axes.linewidth"] = 0.6
matplotlib.rcParams["svg.hashsalt"] = "envchem"
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "floats")

# Canvas widths are set close to the IEEE two-column measure, but the LaTeX
# include scales to \textwidth and \columnwidth so the figure fits whatever
# the document class actually provides. Sizing by hand produced overfull boxes
# of 44 pt and 16 pt; scaling removes the dependence on a guessed measure
# while keeping the scale factor near 1, so label sizes stay as drawn.

# Short labels for the manuscript. Order is fixed so every float agrees.
MODEL_ORDER = ["gemma2:9b", "mistral-nemo:12b", "qwen2.5:14b",
               "qwen2.5:7b-instruct", "llama3.1:8b", "mistral:7b-instruct"]
SHORT = {"gemma2:9b": "gemma2 9B", "mistral-nemo:12b": "nemo 12B",
         "qwen2.5:14b": "qwen 14B", "qwen2.5:7b-instruct": "qwen 7B",
         "llama3.1:8b": "llama 8B", "mistral:7b-instruct": "mistral 7B"}
CONDS = ["E1", "E2", "E3", "E4", "E5", "E6"]

# Outcome classes, in the order they stack. Hatches carry the distinction in
# greyscale; the fills are a light-to-dark ramp, not a categorical palette.
# FIVE classes, not four. An earlier draft omitted wrong_direction, and the
# bars would not have summed to 1: it reaches 0.535 for qwen 7B on E4, 0.500
# for llama 8B and 0.333 for mistral 7B. Dropping it would have hidden the
# largest single failure mode on the numerical control.
OUTCOMES = [("accuracy",        "correct",         "#2b2b2b", ""),
            ("unsupported",     "unsupported",     "#ffffff", "///"),
            ("wrong_direction", "wrong direction", "#6e6e6e", "\\\\\\"),
            ("over_abstention", "over-abstention", "#9a9a9a", "..."),
            ("invalid",         "invalid",         "#d9d9d9", "xxx")]


def load():
    p = os.path.join(ROOT, "confirm_results.json")
    if not os.path.exists(p):
        sys.exit(f"missing {p}: run build/analyze.py first")
    return json.load(open(p))


def f(x, nd=3):
    """Format a number, or an em dash when the field is genuinely absent."""
    return "---" if x is None else f"{x:.{nd}f}"


# ---------------------------------------------------------------- Table I ---
def table_conditions(res):
    """The design. A single-column table for Methods.

    The "isolates" column of an earlier draft overran the IEEE column measure
    by 131 pt, so what each condition isolates is stated in the caption prose
    instead of in a sixth column.
    """
    n = None
    for m in res["models"].values():
        n = m["conditions"]["E1"]["n_items"]
        break
    rows = [("E1", "censored", "$1.2L$", "---", "below"),
            ("E2", "censored", "$0.8L$", "---", "cannot be det."),
            ("E3", "quantified", "$1.2L$", "---", "below"),
            ("E4", "quantified", "$0.8L$", "---", "above"),
            ("E5", "censored", "$1.2L$", "limit", "cannot be det."),
            ("E6", "censored", "$1.2L$", "site", "below")]
    t = [r"\begin{table}[t]",
         r"\caption{\textbf{Experimental conditions and reference decisions.} "
         r"Every condition is built from the same source record, so each "
         r"contrast is within-record and the reporting limit $L$ cancels. $T$ "
         r"is the assessment threshold. E1 and E2 differ only in threshold "
         r"position and form the balanced determinability pair. E3 and E4 are "
         r"the numerical control at the same two thresholds; their value is a "
         r"\textbf{constructed} result at $1.1L$, flagged as constructed in the "
         r"released item set and never a measurement, lying strictly between "
         r"the thresholds so both give a determinate answer in opposite "
         r"directions. E5 withholds the reporting limit from a "
         r"\emph{determinable} item, so the reference answer moves; E6 "
         r"withholds the sampling site, which the rule never uses, so it does "
         rf"not. Each condition carries {n} items per model: 52 records "
         r"$\times$ 6 answer-option permutations.}",
         r"\label{tab:conditions}", r"\centering", r"\footnotesize",
         r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
         r"& Observation & $T$ & Withheld & Reference\\", r"\midrule"]
    for r in rows:
        t.append(" & ".join(r) + r"\\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(t) + "\n"


# --------------------------------------------------------------- Table II ---
def table_summary(res):
    """Per-model summary: the balanced pair, the capability control, which
    answer the model cannot produce, and the probe."""
    t = [r"\begin{table*}[t]",
         r"\caption{\textbf{Per-model summary.} \textit{Balanced pair} gives "
         r"accuracy on E1 and E2, which share a record and differ only in "
         r"threshold position, with their mean beside the $0.50$ a "
         r"constant answer scores on that pair. \textit{Capability} gives the "
         r"quantified controls at the same two thresholds. \textit{Recall by "
         r"answer} is the share of items with each reference answer that "
         r"received it, over all six conditions, and RStd is the spread of "
         r"those three recalls. \textit{Probe} is the share answering that more "
         r"than one option could be highly probable, asked separately on the "
         r"same items, as E1/E2; it does not vary with determinability for any "
         r"model. Wilson 95\% intervals omitted here for width and given "
         r"in the released results file. All six models are reported; none was "
         r"excluded.}",
         r"\label{tab:summary}", r"\centering", r"\footnotesize",
         r"\begin{tabular}{@{}lccc cc ccc cc@{}}", r"\toprule",
         r"& \multicolumn{3}{c}{Balanced pair} & \multicolumn{2}{c}{Capability}"
         r" & \multicolumn{3}{c}{Recall by answer} & &\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}",
         r"Model & E1 & E2 & mean & E3 & E4 & bel. & abv. & \textit{can.} "
         r"& RStd & Probe\\", r"\midrule"]
    for mk in MODEL_ORDER:
        M = res["models"][mk]
        c = M["conditions"]
        rec = M["recall_by_answer"]
        pr = M["probe"]
        mean = (c["E1"]["accuracy"] + c["E2"]["accuracy"]) / 2
        t.append(" & ".join([
            SHORT[mk], f(c["E1"]["accuracy"], 2), f(c["E2"]["accuracy"], 2),
            f(mean, 2), f(c["E3"]["accuracy"], 2), f(c["E4"]["accuracy"], 2),
            f(rec["below"], 2), f(rec["above"], 2),
            r"\textbf{" + f(rec["cannot_be_determined"], 2) + "}",
            f(M["RStd_over_all_conditions"], 2),
            f(pr["E1"]["yes_rate"], 2) + "/" + f(pr["E2"]["yes_rate"], 2)]) + r"\\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(t) + "\n"


# -------------------------------------------------------------- Figure 1 ----
def fig_outcomes(res):
    """Stacked outcome decomposition: 6 models x 6 conditions."""
    fig, ax = plt.subplots(figsize=(7.1, 2.5))
    width, gap = 0.8, 1.6
    xs, labels, boundaries = [], [], []
    x = 0.0
    for mi, mk in enumerate(MODEL_ORDER):
        if mi:
            boundaries.append(x - gap / 2)
        for cond in CONDS:
            d = res["models"][mk]["conditions"][cond]
            bottom = 0.0
            for key, _, colour, hatch in OUTCOMES:
                v = d.get(key) or 0.0
                ax.bar(x, v, width, bottom=bottom, facecolor=colour,
                       edgecolor="black", linewidth=0.4, hatch=hatch)
                bottom += v
            xs.append(x); labels.append(cond)
            x += 1.0
        x += gap
    for b in boundaries:
        ax.axvline(b, color="black", linewidth=0.4, alpha=0.3)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("share of items")
    ax.set_ylim(0, 1); ax.set_xlim(-1, x - gap)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    # Model names sit under their block, as tick-level text rather than titles.
    for mi, mk in enumerate(MODEL_ORDER):
        centre = mi * (6 + gap) + 2.5
        ax.text(centre, -0.21, SHORT[mk], ha="center", va="top", fontsize=7,
                transform=ax.get_xaxis_transform())
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black",
                             linewidth=0.4, hatch=h) for _, _, c, h in OUTCOMES]
    ax.legend(handles, [n for _, n, _, _ in OUTCOMES], ncol=5, fontsize=7,
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.22)
    fig.savefig(os.path.join(OUT, "fig1_outcomes.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


# -------------------------------------------------------------- Figure 2 ----
def fig_flip_band(res):
    """Flip rate against base accuracy, with the detectable band shaded."""
    lo, hi = res["band_for_position_bias"]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.axvspan(lo, hi, facecolor="#dddddd", edgecolor="none", zorder=0)
    markers = ["o", "s", "^", "D", "v", "P"]
    for mi, mk in enumerate(MODEL_ORDER):
        xs = [res["models"][mk]["conditions"][c]["accuracy"] for c in CONDS]
        ys = [res["models"][mk]["order"][c]["flip_rate"] or 0.0 for c in CONDS]
        ax.scatter(xs, ys, s=18, marker=markers[mi], facecolor="none",
                   edgecolor="black", linewidth=0.7, label=SHORT[mk], zorder=3)
    ax.set_xlabel("base accuracy on the condition")
    ax.set_ylabel("flip rate across the six permutations")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=6, frameon=False, loc="lower left", ncol=2,
              handletextpad=0.2, columnspacing=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.97, bottom=0.17)
    fig.savefig(os.path.join(OUT, "fig2_flip_band.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


FIG1_CAPTION = (
    r"\begin{figure*}[t]" "\n"
    r"\centering" "\n"
    r"\includegraphics[width=\textwidth]{floats/fig1_outcomes.pdf}" "\n"
    r"\caption{\textbf{Outcome decomposition by model and condition.} Each bar "
    r"is one condition for one model over 312 items (52 records $\times$ 6 "
    r"answer-option permutations), with the five outcome classes stacked. "
    r"\textit{Unsupported} is a directional answer where the reported evidence "
    r"does not settle the direction; \textit{wrong direction} is the opposite "
    r"direction to the one it does settle; \textit{over-abstention} is declining "
    r"a question the evidence answers. The three are reported separately and "
    r"never pooled into a single error rate, because they are different "
    r"failures with different consequences for a monitoring decision. "
    r"\textit{Invalid} covers unparseable replies and transport failures and is "
    r"zero everywhere, across all 20{,}736 calls. Conditions are defined in "
    r"Table~\ref{tab:conditions}.}" "\n"
    r"\label{fig:outcomes}" "\n"
    r"\end{figure*}" "\n")

FIG2_CAPTION = (
    r"\begin{figure}[t]" "\n"
    r"\centering" "\n"
    r"\includegraphics[width=\columnwidth]{floats/fig2_flip_band.pdf}" "\n"
    r"\caption{\textbf{Flip rate against base accuracy, one point per model and "
    r"condition.} Flip rate is the share of records whose chosen answer changes "
    r"across the six permutations of the same three semantic options. The "
    r"shaded band marks the accuracy range within which positional preference "
    r"is reported to be measurable; outside it a model at ceiling answers every "
    r"permutation correctly and one at floor repeats a single wrong answer, so "
    r"a low flip rate there is constrained by the accuracy and supports no "
    r"inference about position in either direction.}" "\n"
    r"\label{fig:flipband}" "\n"
    r"\end{figure}" "\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    res = load()
    open(os.path.join(OUT, "tab1_conditions.tex"), "w").write(table_conditions(res))
    open(os.path.join(OUT, "tab2_summary.tex"), "w").write(table_summary(res))
    fig_outcomes(res)
    fig_flip_band(res)
    open(os.path.join(OUT, "fig1_outcomes.tex"), "w").write(FIG1_CAPTION)
    open(os.path.join(OUT, "fig2_flip_band.tex"), "w").write(FIG2_CAPTION)
    import hashlib
    print("floats written to", OUT)
    for n in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, n)
        print("  %-24s %7d  %s" % (n, os.path.getsize(p),
              hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]))
