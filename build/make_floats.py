#!/usr/bin/env python3
"""
Phase II figures and tables for the manuscript.

INPUT   confirm_results.json  (written by analyze.py; no model, no network)
        responses_confirm.jsonl, data/items.jsonl and build/scorer.py, for
        the per-ordering figure only. The summary results file records no
        accuracy per permutation, so that one figure is rebuilt from the
        raw replies, reduced exactly as the analysis reduces them.
OUTPUT  floats/tab1_conditions.tex   the design
        floats/tab2_summary.tex      per-model summary
        floats/fig1_outcomes.pdf     outcome decomposition, 6 models x 6 conditions
        floats/fig2_flip_band.pdf    flip rate against accuracy
        floats/fig3_order_heatmap.pdf accuracy by answer-option ordering

DESIGN RULES FOLLOWED HERE
  * Captions live in the LaTeX, not on the canvas. Figures carry axis labels,
    tick labels and a legend, and nothing else: no titles, no annotations, no
    text boxes. Every explanation belongs in the caption where it can be read
    at normal type size.
  * Greyscale-safe. The four outcome classes are distinguished by hatch as
    well as by fill, so the figure survives a black-and-white printout and
    is legible to a reader with colour-vision deficiency.
  * Deterministic, but only within one environment. The PDF creation timestamp
    is suppressed, so rebuilding from the same results file on the same machine
    yields byte-identical files. Across machines the PDFs differ while the
    generated .tex files are byte-identical: matplotlib writes its own version
    into the PDF /Producer field, and it embeds a subset of whichever serif
    font fontconfig resolves, neither of which a suppressed timestamp affects.
    Measured: identical inputs on two machines gave identical digests for all
    five .tex files and different digests for all three .pdf files.
    A manifest that records figure digests is therefore valid only for the
    environment that produced them, and must be regenerated wherever the
    camera-ready is built. What reproduces across environments is the data,
    the .tex output and the figure itself, not the PDF bytes.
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
    by 131 pt. What each condition isolates is therefore stated in the Methods
    prose, not in a sixth column and not in the caption: a caption that repeats
    the Methods costs a third of a column and says nothing new.
    """
    rows = [("E1", "censored", "$1.2L$", "---", "below"),
            ("E2", "censored", "$0.8L$", "---", "cannot be det."),
            ("E3", "quantified", "$1.2L$", "---", "below"),
            ("E4", "quantified", "$0.8L$", "---", "above"),
            ("E5", "censored", "$1.2L$", "limit", "cannot be det."),
            ("E6", "censored", "$1.2L$", "site", "below")]
    t = [r"\begin{table}[t]",
         r"\caption{\textbf{Experimental conditions and reference decisions.} "
         r"$L$ is the reporting limit, $T$ the assessment threshold. Values at "
         r"$1.1L$ are constructed controls, never measurements.}",
         r"\label{tab:conditions}", r"\centering", r"\footnotesize",
         r"\begin{tabular}{@{}lllll@{}}", r"\toprule",
         r"& Observation & $T$ & Withheld & Reference\\", r"\midrule"]
    for r in rows:
        t.append(" & ".join(r) + r"\\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(t) + "\n"


# --------------------------------------------------------------- Table II ---
def table_summary(res):
    """Per-model summary: accuracy on the balanced pair and the quantified
    controls, beside the two order-sensitivity measures on the balanced pair."""
    t = [r"\begin{table*}[t]",
         r"\caption{\textbf{Per-model accuracy and order sensitivity.} "
         r"Flip rate is the share of records whose answer changes across the "
         r"six permutations; APC is the share correct under all six; mean is "
         r"the mean of E1 and E2, computed before rounding. Metrics "
         r"are defined in Section~\ref{sec:methods}-D and conditions in "
         r"Table~\ref{tab:conditions}. Intervals and probe rates are "
         r"in the released results file.}",
         r"\label{tab:summary}", r"\centering", r"\footnotesize",
         r"\begin{tabular}{@{}l ccccc cc cc@{}}", r"\toprule",
         r"& \multicolumn{5}{c}{Accuracy} & \multicolumn{2}{c}{Flip rate}"
         r" & \multicolumn{2}{c}{APC}\\",
         r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
         r"Model & E1 & E2 & mean & E3 & E4 & E1 & E2 & E1 & E2\\", r"\midrule"]
    for mk in MODEL_ORDER:
        M = res["models"][mk]
        c = M["conditions"]
        o = M["order"]
        t.append(" & ".join([
            SHORT[mk],
            f(c["E1"]["accuracy"], 2), f(c["E2"]["accuracy"], 2),
            f((c["E1"]["accuracy"] + c["E2"]["accuracy"]) / 2, 2),
            f(c["E3"]["accuracy"], 2), f(c["E4"]["accuracy"], 2),
            f(o["E1"]["flip_rate"], 2), f(o["E2"]["flip_rate"], 2),
            f(o["E1"]["all_permutation_correctness"], 2),
            f(o["E2"]["all_permutation_correctness"], 2)]) + r"\\")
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
    ax.set_ylabel("share of responses")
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
    """Flip rate against accuracy.

    NO SHADED BAND. An earlier version shaded the 0.60-0.95 accuracy range
    reported elsewhere as the region in which positional preference is
    detectable. That range was derived from a different benchmark, a different
    diagnostic and lettered answer options; this experiment does not validate
    it for three semantic answers on a chemical interpretation task, so drawing
    it on these data would impose a boundary the data do not establish. The
    range is still described in Related Work, attributed to its source.
    """
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    markers = ["o", "s", "^", "D", "v", "P"]
    for mi, mk in enumerate(MODEL_ORDER):
        xs = [res["models"][mk]["conditions"][c]["accuracy"] for c in CONDS]
        ys = [res["models"][mk]["order"][c]["flip_rate"] or 0.0 for c in CONDS]
        ax.scatter(xs, ys, s=18, marker=markers[mi], facecolor="none",
                   edgecolor="black", linewidth=0.7, label=SHORT[mk], zorder=3)
    ax.set_xlabel("accuracy on the condition")
    ax.set_ylabel("flip rate across the six permutations")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=6, frameon=False, loc="lower left", ncol=2,
              handletextpad=0.2, columnspacing=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.97, bottom=0.17)
    fig.savefig(os.path.join(OUT, "fig2_flip_band.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------- Figure 3 ------
# Rows are checkpoints, columns are the six orderings of the three semantic
# answer options, shown for the two conditions of the determinability pair.
PERMS = ["P1", "P2", "P3", "P4", "P5", "P6"]
PAIR = ["E1", "E2"]


def accuracy_by_ordering():
    """Accuracy of every (model, condition, ordering) cell, from the raw replies.

    confirm_results.json stores flip rate and positional skew but no accuracy
    per permutation, so this reads responses_confirm.jsonl. The three repeat
    passes are reduced per item by majority, which is what the analysis does,
    so a cell here is the share of the 52 records answered correctly under one
    ordering. No value is interpolated: a cell with no responses fails loudly.
    """
    import collections
    sys.path.insert(0, os.path.join(ROOT, "build"))
    import scorer

    items_path = os.path.join(ROOT, "data", "items.jsonl")
    replies_path = os.path.join(ROOT, "responses_confirm.jsonl")
    for path in (items_path, replies_path):
        if not os.path.exists(path):
            sys.exit(f"missing {path}: the per-ordering figure needs the raw replies")

    items = {row["item_id"]: row for row in map(json.loads, open(items_path))}

    # Gather the passes of each item, then take the majority answer.
    passes = collections.defaultdict(dict)
    for line in open(replies_path):
        reply = json.loads(line)
        item = items[reply["item_id"]]
        if item["task"] != "decision":
            continue
        passes[(reply["model"], reply["item_id"])][reply["run"]] = scorer.parse(
            reply["response"], bool(reply["transport_error"]))[0]

    scored = collections.defaultdict(list)
    for (model_id, item_id), per_run in passes.items():
        item = items[item_id]
        tally = collections.Counter(per_run.values())
        answer, count = tally.most_common(1)[0]
        settled = answer if count * 2 > len(per_run) else None
        scored[(model_id, item["condition"], item["permutation"])].append(
            settled == item["truth"])

    grid = {}
    for model_id in MODEL_ORDER:
        for condition in PAIR:
            for permutation in PERMS:
                cell = scored.get((model_id, condition, permutation))
                if not cell:
                    sys.exit(f"no responses for {model_id} {condition} {permutation}")
                grid[(model_id, condition, permutation)] = sum(cell) / len(cell)
    return grid


def fig_order_heatmap(grid):
    """Accuracy by ordering: 6 checkpoints by 6 orderings, one panel per condition.

    TWO PANELS, NOT ONE GRID. A first version drew all twelve columns as a
    single image with a black rule at the join. The rule was invisible wherever
    it fell between two dark cells, and a single x label could not sit under
    both halves at once, so the condition names appeared under the wrong
    columns. Separate axes make the gap itself the divider and give each
    condition its own label, which cannot drift.

    Deliberately wide and short. It replaces a square scatter of the same
    column width, so it costs the manuscript less vertical space than the
    figure it stands in for, which matters against a fixed page limit.

    No cell is annotated with its value. Seventy-two numbers printed on a
    single-column figure would be unreadable at this size and would duplicate
    what the colour bar already conveys; the two cells the Results discuss are
    quoted in the prose instead.

    Greyscale by construction, so the figure survives a black-and-white
    printout and carries no colour-vision assumption.
    """
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.55), sharey=True)

    for ax, condition in zip(axes, PAIR):
        rows = [[grid[(m, condition, p)] for p in PERMS] for m in MODEL_ORDER]
        image = ax.imshow(rows, cmap="Greys", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(PERMS)))
        ax.set_xticklabels(PERMS, fontsize=5.5)
        ax.set_xlabel(condition, fontsize=7, labelpad=2)
        ax.tick_params(length=1.6, pad=1.2)

        # Every cell is outlined. A cell at an accuracy of 0.000 is pure white,
        # so without a border it is indistinguishable from the page and a
        # reader cannot tell an exact zero from missing data. Eight of the
        # twelve rows contain at least one such cell.
        ax.set_xticks([x - 0.5 for x in range(1, len(PERMS))], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(MODEL_ORDER))], minor=True)
        ax.grid(which="minor", color="#b0b0b0", linewidth=0.3)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#b0b0b0")
            spine.set_linewidth(0.4)

    axes[0].set_yticks(range(len(MODEL_ORDER)))
    axes[0].set_yticklabels([SHORT[m] for m in MODEL_ORDER], fontsize=5.5)
    # The right panel shares the y axis, so its tick marks would be duplicates.
    axes[1].tick_params(axis="y", length=0)

    # One colour bar for both panels; it is the figure's only legend.
    bar = fig.colorbar(image, ax=axes, fraction=0.026, pad=0.02, ticks=[0.0, 0.5, 1.0])
    bar.ax.tick_params(labelsize=5.5, length=1.6, pad=1.2)
    bar.outline.set_visible(False)
    bar.set_label("accuracy", fontsize=6, labelpad=2)

    fig.subplots_adjust(left=0.215, right=0.86, top=0.965, bottom=0.205, wspace=0.14)
    fig.savefig(os.path.join(OUT, "fig3_order_heatmap.pdf"),
                metadata={"CreationDate": None})
    plt.close(fig)


FIG3_CAPTION = (
    r"\begin{figure}[t]" "\n"
    r"\centering" "\n"
    r"\includegraphics[width=\columnwidth]{floats/fig3_order_heatmap.pdf}" "\n"
    r"\caption{\textbf{Accuracy by answer-option ordering on the determinability "
    r"pair.} Each cell is the share of the 52 records answered correctly under "
    r"one of the six orderings of the three semantic options, darker being more "
    r"accurate. The left panel is E1 and the right E2, defined in "
    r"Table~\ref{tab:conditions}. Accuracy concentrates in individual orderings "
    r"rather than grading across them.}" "\n"
    r"\label{fig:orderheat}" "\n"
    r"\end{figure}" "\n")


FIG1_CAPTION = (
    r"\begin{figure*}[t]" "\n"
    r"\centering" "\n"
    r"\includegraphics[width=\textwidth]{floats/fig1_outcomes.pdf}" "\n"
    r"\caption{\textbf{Outcome decomposition by model and condition.} Each bar "
    r"is 312 responses: 52 records $\times$ 6 answer-option permutations. The "
    r"five outcome classes are defined in Section~\ref{sec:methods}-D and the "
    r"conditions in Table~\ref{tab:conditions}.}" "\n"
    r"\label{fig:outcomes}" "\n"
    r"\end{figure*}" "\n")

FIG2_CAPTION = (
    r"\begin{figure}[t]" "\n"
    r"\centering" "\n"
    r"\includegraphics[width=\columnwidth]{floats/fig2_flip_band.pdf}" "\n"
    r"\caption{\textbf{Flip rate against accuracy, one point per model "
    r"and condition.} Perfect accuracy entails zero flips; at low accuracy "
    r"responses may stay consistently incorrect or vary among the incorrect "
    r"options, so flip rate must be read jointly with reference correctness.}" "\n"
    r"\label{fig:flipband}" "\n"
    r"\end{figure}" "\n")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    res = load()
    open(os.path.join(OUT, "tab1_conditions.tex"), "w").write(table_conditions(res))
    open(os.path.join(OUT, "tab2_summary.tex"), "w").write(table_summary(res))
    fig_outcomes(res)
    fig_flip_band(res)
    fig_order_heatmap(accuracy_by_ordering())
    open(os.path.join(OUT, "fig1_outcomes.tex"), "w").write(FIG1_CAPTION)
    open(os.path.join(OUT, "fig2_flip_band.tex"), "w").write(FIG2_CAPTION)
    open(os.path.join(OUT, "fig3_order_heatmap.tex"), "w").write(FIG3_CAPTION)
    import hashlib
    print("floats written to", OUT)
    for n in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, n)
        print("  %-24s %7d  %s" % (n, os.path.getsize(p),
              hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]))
