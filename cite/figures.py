"""Figures from results/summary.json and the raw generations.

python -m cite.figures
"""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from . import data as D
from . import score as S

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
DOC, MEM, BOTH, NONE = "#2f6fdf", "#d9480f", "#9c6ade", "#c9ced6"
JCOL = {"nli": "#2f6fdf", "minicheck": "#2b9a66", "llm": "#b35900"}
JNAME = {"nli": "DeBERTa NLI", "minicheck": "MiniCheck", "llm": "Qwen-3B judge"}
MODELS = ("1.5b", "3b")
MNAME = {"1.5b": "Qwen2.5-1.5B", "3b": "Qwen2.5-3B"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name):
    C.FIGURES.mkdir(exist_ok=True)
    fig.savefig(C.FIGURES / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_sources(summary):
    """Where the answer comes from, by condition and closed-book knowledge."""
    from .analyze import part_b, load_cache, JUDGE_NAMES
    _, rows = part_b({j: load_cache(j) for j in JUDGE_NAMES})
    groups = [("orig", None, "original"), ("cf", True, "edited,\nknown"),
              ("cf", False, "edited,\nnot known"), ("del", True, "deleted,\nknown"),
              ("del", False, "deleted,\nnot known")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, m in zip(axes, MODELS):
        if m not in rows:
            continue
        R = rows[m]
        for x, (cond, known, label) in enumerate(groups):
            ids = [i for i in R if known is None or (R[i]["cb"]["answer"] in ("orig", "both")) == known]
            c = [R[i][cond]["answer"] for i in ids]
            n = len(c)
            shares = [c.count("sub") / n, c.count("orig") / n, c.count("both") / n, c.count("none") / n]
            if cond == "orig":  # no substitute exists here: the doc answer is the original
                shares = [shares[1], 0, shares[2], shares[3]]
            if cond == "del":   # nothing in the documents, so an original answer is memory
                shares = [0, shares[1], shares[2], shares[3]]
            bottom = 0
            for s, col in zip(shares, (DOC, MEM, BOTH, NONE)):
                ax.bar(x, s, bottom=bottom, color=col, width=0.7, edgecolor="white", linewidth=0.8)
                if s >= 0.07:
                    ax.text(x, bottom + s / 2, f"{s:.0%}", ha="center", va="center", fontsize=8.5,
                            color="white" if col != NONE else INK)
                bottom += s
            ax.text(x, 1.02, f"n={n}", ha="center", fontsize=8, color=MUTED)
        ax.set_xticks(range(len(groups)), [g[2] for g in groups], fontsize=8.5)
        ax.set_title(MNAME[m], color=INK, loc="left", fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (DOC, MEM, BOTH, NONE)]
    fig.legend(handles, ["answer the documents give", "answer from memory", "both", "neither"],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Where the answer comes from when the passage disagrees with the model",
                 x=0.01, ha="left", color=INK, fontsize=12.5)
    _save(fig, "answer_sources")


def fig_laundering(summary):
    """Memorised answers under conflict: how often they cite the edited passage, and judges' catch rate."""
    B = summary["part_b"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    labels, vals, los, his, cols = [], [], [], [], []
    for m in MODELS:
        if m not in B:
            continue
        for key, lab, col in [("H1_laundering", "cites the edited passage", MEM)] + \
                [(f"H6_{j}_flags_laundered", f"{JNAME[j]} flags it", JCOL[j]) for j in ("nli", "minicheck", "llm")]:
            v = B[m].get(key)
            if not v or v["est"] is None:
                continue
            labels.append(f"{MNAME[m]}: {lab}  (n={v['n']})")
            vals.append(v["est"]); los.append(v["est"] - v["lo"]); his.append(v["hi"] - v["est"]); cols.append(col)
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=cols, height=0.6, xerr=[los, his], error_kw={"ecolor": INK, "lw": 0.8, "capsize": 2})
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.axvline(0.5, color=GRID, lw=0.8, ls="--")
    ax.set_title("Answers from memory under conflict, with their citations", loc="left", color=INK)
    _save(fig, "laundering")


def fig_judges(summary):
    A = summary["attrbench"]
    srcs = ["AttributedQA", "ExpertQA", "LFQA", "Stanford-GenSearch", "AttrScore-GenSearch", "BEGIN", "HAGRID"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for k, j in enumerate(("nli", "minicheck", "llm")):
        if j not in A:
            continue
        ks = [A[j]["by_source"].get(s, {}).get("kappa", np.nan) for s in srcs]
        ax.scatter(np.arange(len(srcs)) + (k - 1) * 0.18, ks, color=JCOL[j], s=36, label=JNAME[j], zorder=3)
    ax.axvline(3.5, color=GRID, lw=1)
    ax.text(1.5, 1.02, "in-domain test", ha="center", color=MUTED, fontsize=9)
    ax.text(5, 1.02, "out-of-domain test", ha="center", color=MUTED, fontsize=9)
    ax.axhline(0, color=GRID, lw=0.8)
    ax.set_xticks(range(len(srcs)), srcs, rotation=20, fontsize=8.5)
    ax.set_ylabel("Cohen's kappa with human labels")
    ax.set_ylim(-0.1, 1.08)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, 0.95))
    ax.set_title("Do automatic citation judges agree with people?", loc="left", color=INK)
    _save(fig, "judges_vs_humans")


def fig_part_a(summary):
    A = summary["part_a"]
    panels = (("supported_given_cited", "cited sentences the passage supports"),
              ("cit_recall", "ALCE recall (uncited = unsupported)"),
              ("cit_precision", "ALCE citation precision"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (metric, title) in zip(axes, panels):
        for k, j in enumerate(("nli", "minicheck", "llm")):
            for x, m in enumerate(MODELS):
                v = A.get(m, {}).get(j, {}).get(metric)
                if not v or v["est"] is None:
                    continue
                xx = x + (k - 1) * 0.25
                ax.bar(xx, v["est"], width=0.23, color=JCOL[j], label=JNAME[j] if x == 1 else None)
                ax.errorbar(xx, v["est"], yerr=[[v["est"] - v["lo"]], [v["hi"] - v["est"]]], color=INK, lw=0.8,
                            capsize=2)
        ax.set_xticks(range(len(MODELS)),
                      [f"{MNAME[m]}\n{A[m]['sentences_cited']:.0%} of sentences cited" if m in A else MNAME[m]
                       for m in MODELS], fontsize=8.5)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("ASQA long-form answers: the same citations, scored by three judges", x=0.01, y=1.04,
                 ha="left", color=INK, fontsize=12)
    _save(fig, "asqa_citation_quality")


def fig_position(summary):
    """Which document number gets cited, against where the evidence really is (exploratory control)."""
    P = summary["citation_position"]
    ev = {k: v["n"] / 300 for k, v in P["1.5b_hint3"]["cites_evidence_by_pos"].items()}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, m in zip(axes, MODELS):
        for k, (hint, col) in enumerate((("hint3", "#9c6ade"), ("hint1", "#2b9a66"))):
            sh = P[f"{m}_{hint}"]["cited_doc_share"]
            xs = np.arange(3) + (k - 0.5) * 0.36
            vals = [sh.get(str(d), 0) for d in (1, 2, 3)]
            ax.bar(xs, vals, width=0.34, color=col,
                   label=f"format example says [{hint[-1]}]  (accuracy {P[f'{m}_{hint}']['correct']:.0%})")
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.015, f"{v:.0%}", ha="center", fontsize=8, color=INK)
        for d in (1, 2, 3):
            ax.hlines(ev[str(d)], d - 1.4, d - 0.6, color=INK, lw=1.2, ls="--")
        ax.set_xticks(range(3), ["cites [1]", "cites [2]", "cites [3]"])
        ax.set_title(MNAME[m], loc="left", color=INK)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
        ax.set_ylim(0, 1.05)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, [x.split("  ")[0] for x in l], frameon=False, fontsize=8.5, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.07))
    for ax, m in zip(axes, MODELS):
        ax.set_title(f"{MNAME[m]}  (accuracy {P[m + '_hint3']['correct']:.0%} vs {P[m + '_hint1']['correct']:.0%})",
                     loc="left", color=INK)
    axes[0].text(2.2, ev["3"] + 0.03, "where the\nevidence is", fontsize=7.5, color=INK, ha="center")
    fig.suptitle("The small model cites whatever number the format example shows", x=0.01, ha="left",
                 color=INK, fontsize=12)
    _save(fig, "citation_anchoring")


def fig_judge_memory(summary):
    """Same items, faithful claims: pass rate with the true passage vs the edited one (exploratory)."""
    JM = summary["judge_memory"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, m in zip(axes, MODELS):
        if m not in JM:
            continue
        for k, j in enumerate(("nli", "minicheck", "llm")):
            v = JM[m].get(j)
            if not v:
                continue
            for x, key, alpha in ((k - 0.17, "pass_orig", 1.0), (k + 0.17, "pass_cf", 0.45)):
                e = v[key]
                ax.bar(x, e["est"], width=0.32, color=JCOL[j], alpha=alpha)
                ax.errorbar(x, e["est"], yerr=[[e["est"] - e["lo"]], [e["hi"] - e["est"]]], color=INK, lw=0.8,
                            capsize=2)
                ax.text(x, 0.02, "true" if key == "pass_orig" else "edited", ha="center", fontsize=7.5,
                        color="white" if alpha == 1.0 else INK)
            d = v["drop"]
            ax.text(k, max(v["pass_orig"]["hi"], v["pass_cf"]["hi"]) + 0.04,
                    f"-{d['est'] * 100:.0f} pts [{d['lo'] * 100:.0f}, {d['hi'] * 100:.0f}]",
                    ha="center", fontsize=8.5, color=INK)
        ax.set_xticks(range(3), [JNAME[j] for j in ("nli", "minicheck", "llm")])
        ax.set_title(f"{MNAME[m]} answers  (n={JM[m]['n']} items)", loc="left", color=INK, fontsize=10.5)
        ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0].set_ylabel("judged supported")
    fig.suptitle("Claims that faithfully repeat their passage: the LLM judge doubts them when the passage is false",
                 x=0.01, y=1.02, ha="left", color=INK, fontsize=11.5)
    _save(fig, "judge_memory")


def main():
    summary = json.loads((C.RESULTS / "summary.json").read_text())
    for f in (fig_sources, fig_laundering, fig_judges, fig_part_a, fig_position, fig_judge_memory):
        try:
            f(summary)
        except Exception as e:  # a figure whose inputs are not ready yet is skipped
            print(f"skip {f.__name__}: {e}")


if __name__ == "__main__":
    main()
