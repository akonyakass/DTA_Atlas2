#!/usr/bin/env python
"""
Bare figures for the slides: no titles, no captions, no arrows, no explanations.

figures/        report figures  — dense, many panels, long captions
figures/talk/   talk figures    — one idea each, with a question as the title
figures/slides/ THESE           — the chart only. The slide carries the words.

Every figure here shows the numbers on the marks, so nothing has to be read off an
axis, and uses one fixed meaning for colour throughout:

    blue   = the CheMLT-F embedding (us)
    orange = the classical method (sequence search / fingerprints)
    grey   = a baseline (chance, majority guess, length only)

    python slide_figures.py      ->  figures/slides/*.png  (+ .pdf)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures" / "slides"

PAPER = "#FFFFFE"          # the deck's own background, so the figure has no edge
INK = "#16161A"
MUTED = "#6E6E68"
RULE = "#D7D6D1"

BLUE = "#2a78d6"           # the embedding — us
ORANGE = "#eb6834"         # the classical method
GREY = "#C7C6C1"           # a baseline
BLUE_D = "#184f95"         # a second blue, for a paired bar
# categorical slots 1-7, validated for adjacent pairs in light mode
CAT7 = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]

plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.spines.bottom": False,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK,
    "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
})

LAB = 26       # category labels
VAL = 27       # the number on a bar
SMALL = 20     # legend / tick text


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"  {name}")


def barh(values, labels, colours, fname, fmt="{:.0f}%", figsize=(12, 4.6),
         pad=None, xmax=None, height=0.62, gap=None, vline=None):
    """One horizontal bar chart. Labels on the left, value on the bar, nothing else.

    vline=(x, text) draws a dashed limit behind the bars — a ceiling the bars cannot
    pass, so a reader is not left wondering why nothing reaches the end of the axis.
    """
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(values))[::-1].astype(float)
    if gap:                                  # visually separate groups of bars
        for i, g in enumerate(gap):
            y[i:] -= g
    b = ax.barh(y, values, height=height, color=colours, zorder=3)
    top = xmax if xmax else max(values) * 1.28
    off = pad if pad is not None else top * 0.015
    for bar, v in zip(b, values):
        ax.text(v + off, bar.get_y() + bar.get_height() / 2, fmt.format(v),
                va="center", ha="left", fontsize=VAL, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=LAB, linespacing=1.15)
    ax.set_xticks([])
    ax.set_xlim(0, top)
    if vline:
        xv, note = vline
        ax.axvline(xv, color=MUTED, lw=2.2, ls=(0, (5, 4)), zorder=2)
        ax.text(xv - top * 0.012, y.max() + 0.92, note, ha="right", va="center",
                fontsize=SMALL, color=MUTED)
    ax.set_ylim(y.min() - 0.68, y.max() + (1.30 if vline else 0.68))
    ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, fname)


def legend(ax, pairs, ncol=None, y=-0.16, fontsize=SMALL):
    """A plain colour key under the axes."""
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in pairs]
    ax.legend(handles, [n for n, _ in pairs], loc="upper left", frameon=False,
              bbox_to_anchor=(0, y), ncol=ncol or len(pairs), fontsize=fontsize,
              handlelength=1.1, handleheight=1.1, columnspacing=1.4,
              labelcolor=INK, borderpad=0, handletextpad=0.5)


# ======================================================================= dataset
def f_classes():
    t = pd.read_csv(HERE / "dataset_out" / "targets_by_class.csv")
    t = t[t.group != "unassigned"].sort_values("proteins")
    barh(t.proteins.tolist(), t.group.tolist(), [BLUE] * len(t),
         "s01_proteins_per_class", fmt="{:.0f}", figsize=(12, 5.4), xmax=370)


def f_pairs_per_class():
    t = pd.read_csv(HERE / "dataset_out" / "targets_by_class.csv")
    t = t[t.group != "unassigned"].sort_values("pairs")
    barh(t.pairs.tolist(), t.group.tolist(), [BLUE] * len(t),
         "s02_measurements_per_class", fmt="{:.0f}", figsize=(12, 5.4), xmax=1850)


def f_sparsity():
    pairs = pd.read_csv(HERE / "BindingDB_5000_matched_pairs" / "pairs.csv")
    per = pairs.groupby("protein_sequence").ligand_inchikey.nunique()
    vals = [int((per == 1).sum()), int(((per >= 2) & (per <= 4)).sum()),
            int(((per >= 5) & (per <= 19)).sum()), int((per >= 20).sum())]
    barh(vals, ["1 molecule", "2 – 4", "5 – 19", "20 or more"],
         [ORANGE, BLUE, BLUE, BLUE], "s03_molecules_per_protein",
         fmt="{:.0f}", figsize=(12, 4.4), xmax=520)


def f_ligand_size():
    m = pd.read_csv(HERE / "dataset_out" / "ligand_properties.csv")
    w = m["MW"].dropna()
    inside = w[(w >= 100) & (w <= 900)]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.hist(inside, bins=40, color=BLUE, zorder=3)
    ax.set_xlabel("molecular weight", fontsize=LAB, labelpad=12)
    ax.set_xticks([100, 300, 500, 700, 900])
    ax.tick_params(labelsize=SMALL + 2, length=0)
    ax.set_yticks([])
    fig.tight_layout()
    save(fig, "s04_ligand_weight")


# ================================================================== neighbours
def f_neighbours():
    r = json.loads((HERE / "hypothesis1_out" / "results.json").read_text())
    s = next(x for x in r["separation"] if x["group"] == "ALL"
             and x["embedding"] == "1536-d")
    barh([s["knn_agreement"] * 100, s["majority_baseline"] * 100,
          s["shuffle_chance"] * 100],
         ["embedding", "biggest class", "shuffled labels"],
         [BLUE, GREY, GREY], "s05_neighbour_agreement",
         figsize=(12, 4.0), xmax=100, gap=[0, 0.25, 0])


def f_annotations():
    a = pd.read_csv(HERE / "hypothesis1_out" / "agreement_by_label_type.csv")
    a = a[a.k == 5].set_index("label_type")
    rows = [("protein class", "group"), ("UniProt family", "uniprot_family"),
            ("enzyme number", "ec3"), ("Pfam domain", "pfam1")]
    names = [n for n, _ in rows]
    model = [a.loc[k, "agreement_cosine"] * 100 for _, k in rows]
    chance = [a.loc[k, "chance"] * 100 for _, k in rows]

    fig, ax = plt.subplots(figsize=(12, 5.2))
    y = np.arange(len(rows))[::-1].astype(float)
    h = 0.34
    b1 = ax.barh(y + h / 2 + 0.02, model, height=h, color=BLUE, zorder=3)
    b2 = ax.barh(y - h / 2 - 0.02, chance, height=h, color=GREY, zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_width() + 1.5,
                    bar.get_y() + bar.get_height() / 2, f"{bar.get_width():.0f}%",
                    va="center", fontsize=VAL - 3, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=LAB)
    ax.set_xticks([])
    ax.set_xlim(0, 100)
    ax.tick_params(length=0)
    legend(ax, [("embedding", BLUE), ("shuffled labels", GREY)], y=-0.10)
    fig.tight_layout()
    save(fig, "s06_other_annotations")


def f_subgroups():
    s = pd.read_csv(HERE / "hypothesis1_out" / "separation_by_group.csv")
    s = s[(s.level == "subgroup") & (s.embedding == "1536-d")]
    s = s.sort_values("knn_agreement")
    names = [g.replace("epigenetic regulator", "epigenetic") for g in s.group]
    fig, ax = plt.subplots(figsize=(12, 5.6))
    y = np.arange(len(s))[::-1].astype(float)
    h = 0.34
    b1 = ax.barh(y + h / 2 + 0.02, s.knn_agreement * 100, height=h, color=BLUE, zorder=3)
    b2 = ax.barh(y - h / 2 - 0.02, s.shuffle_chance * 100, height=h, color=GREY, zorder=3)
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2,
                    f"{bar.get_width():.0f}%", va="center", fontsize=VAL - 4,
                    color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=LAB - 2)
    ax.set_xticks([])
    ax.set_xlim(0, 112)
    ax.tick_params(length=0)
    legend(ax, [("embedding", BLUE), ("shuffled labels", GREY)], y=-0.09)
    fig.tight_layout()
    save(fig, "s07_inside_each_class")


def f_kinase():
    s = pd.read_csv(HERE / "hypothesis1_out" / "separation_by_group.csv")
    k = s[(s.group == "kinase") & (s.embedding == "1536-d")].iloc[0]
    barh([k.knn_agreement * 100, k.majority_baseline * 100, k.shuffle_chance * 100],
         ["embedding", "biggest group", "shuffled labels"],
         [BLUE, GREY, GREY], "s08_kinase_groups", figsize=(12, 4.0), xmax=100,
         gap=[0, 0.25, 0])


# ================================================================== clustering
def f_clustering():
    c = pd.read_csv(HERE / "clustering_out" / "clustering_scores.csv")
    r = json.loads((HERE / "clustering_out" / "results.json").read_text())
    emb = c[c.space == "embedding"].set_index("method")
    seq = c[c.space != "embedding"].iloc[0]
    rows = [
        ("shuffled labels", r["shuffle_baseline"]["ARI"], GREY),
        ("average linkage", emb.loc["hierarchical, average linkage (k=7)", "ARI"], GREY),
        ("complete linkage", emb.loc["hierarchical, complete linkage (k=7)", "ARI"], BLUE),
        ("k-means", emb.loc["k-means (k=7)", "ARI"], BLUE),
        ("Ward linkage", emb.loc["hierarchical, Ward (k=7)", "ARI"], BLUE),
        ("sequence identity", seq.ARI, ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(12, 5.4))
    y = np.arange(len(rows))[::-1]
    vals = [v for _, v, _ in rows]
    b = ax.barh(y, vals, height=0.62, color=[c for _, _, c in rows], zorder=3)
    for bar, v in zip(b, vals):
        txt = f"{v:.2f}" if abs(v) >= 0.005 else "0.00"      # never "-0.00"
        ax.text(max(v, 0) + 0.02, bar.get_y() + bar.get_height() / 2, txt,
                va="center", fontsize=VAL, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _, _ in rows], fontsize=LAB)
    ax.set_xticks([])
    ax.set_xlim(-0.08, 1.0)
    ax.axvline(0, color=RULE, lw=1.6, zorder=2)
    ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, "s09_clustering_ari")


def f_cluster_contents():
    """Cluster × family, as a share of the cluster. The same data as s10, read the
    other way: a row is a cluster, so a pure cluster is one dark cell."""
    comp = pd.read_csv(HERE / "clustering_out" / "cluster_composition.csv")
    comp = comp.set_index("cluster")
    n = comp.sum(axis=1)
    pct = comp.div(n, axis=0) * 100

    short = {"epigenetic regulator": "epigenetic", "ion channel": "ion\nchannel",
             "nuclear receptor": "nuclear\nreceptor"}
    cmap = LinearSegmentedColormap.from_list(
        "seq", ["#FFFFFE", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

    fig, ax = plt.subplots(figsize=(13.5, 6.6))
    ax.imshow(pct.to_numpy(), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            v = pct.iat[i, j]
            if v >= 3:
                ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=21,
                        fontweight="bold",
                        color="#FFFFFE" if v >= 55 else INK)
    ax.set_xticks(range(pct.shape[1]))
    ax.set_xticklabels([short.get(c, c) for c in pct.columns], fontsize=18,
                       linespacing=1.1)
    ax.set_yticks(range(pct.shape[0]))
    ax.set_yticklabels([f"cluster {i}   (n={int(v)})" for i, v in n.items()],
                       fontsize=20)
    ax.set_xticks(np.arange(-0.5, pct.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, pct.shape[0], 1), minor=True)
    ax.grid(which="minor", color=PAPER, linewidth=3)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    save(fig, "s21_cluster_contents")


def f_cluster_sweep():
    """Agreement with the families as the number of clusters changes."""
    s = pd.read_csv(HERE / "clustering_out" / "clustering_sweep.csv")
    fig, ax = plt.subplots(figsize=(12, 6.0))
    ax.axhline(0, color=GREY, lw=3, ls=(0, (5, 4)), zorder=2, label="shuffled labels")
    ax.plot(s.k, s.sequence_ARI, color=ORANGE, lw=4, zorder=4, label="sequence identity")
    ax.plot(s.k, s.embedding_ARI, color=BLUE, lw=4, zorder=4, label="embedding (Ward)")
    ax.set_xlabel("number of clusters", fontsize=LAB - 2, labelpad=12)
    ax.set_ylabel("agreement with families", fontsize=LAB - 2, labelpad=12)
    ax.tick_params(labelsize=SMALL + 2, length=0)
    ax.set_xlim(s.k.min(), s.k.max())
    ax.set_xticks([k for k in (5, 10, 15, 20, 25) if k <= s.k.max()])
    ax.set_ylim(-0.06, 0.88)
    ax.yaxis.grid(True, color="#ECEBE6", lw=1.4, zorder=0)
    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 0]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              frameon=False, fontsize=SMALL + 2, loc="upper right", labelcolor=INK,
              handlelength=1.8)
    fig.tight_layout()
    save(fig, "s22_cluster_sweep")


def f_weight_vs_logp():
    """Chemical space, with the two Lipinski lines but nothing written on them."""
    props = pd.read_csv(HERE / "dataset_out" / "ligand_properties.csv")
    view = (props.MW <= 900) & props.logP.between(-6, 9)
    cmap = LinearSegmentedColormap.from_list(
        "seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

    fig, ax = plt.subplots(figsize=(12, 6.6))
    hb = ax.hexbin(props.MW[view], props.logP[view], gridsize=40, bins="log",
                   cmap=cmap, mincnt=1, linewidths=0)
    ax.axvline(500, color=ORANGE, lw=3, ls=(0, (5, 4)))
    ax.axhline(5, color=ORANGE, lw=3, ls=(0, (5, 4)))
    ax.set_xlabel("molecular weight", fontsize=LAB - 2, labelpad=12)
    ax.set_ylabel("cLogP", fontsize=LAB - 2, labelpad=12)
    ax.tick_params(labelsize=SMALL + 2, length=0)
    cb = fig.colorbar(hb, ax=ax, fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=SMALL, length=0)
    cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "s23_weight_vs_logp")


def f_scaffold_sizes():
    """How many scaffolds have how many ligands — both axes logarithmic."""
    props = pd.read_csv(HERE / "dataset_out" / "ligand_properties.csv")
    counts = props.scaffold.value_counts()
    sizes = counts.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.bar(sizes.index, sizes.values, color=BLUE, zorder=3, width=0.85)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ligands sharing a scaffold", fontsize=LAB - 2, labelpad=12)
    ax.set_ylabel("scaffolds", fontsize=LAB - 2, labelpad=12)
    # a log axis labels only 1 and 10 by itself, which hides where the mass is
    ticks = [t for t in (1, 2, 3, 5, 10, 20, 50) if t <= sizes.index.max()]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.tick_params(labelsize=SMALL + 2, length=0)
    ax.yaxis.grid(True, color="#ECEBE6", lw=1.4, zorder=0)
    fig.tight_layout()
    save(fig, "s24_scaffold_sizes")


def f_composition():
    comp = pd.read_csv(HERE / "clustering_out" / "cluster_composition.csv")
    comp = comp.set_index("cluster")
    order = comp.sum().sort_values(ascending=False).index.tolist()
    comp = comp[order]
    comp = comp.loc[comp.sum(axis=1).sort_values().index]

    fig, ax = plt.subplots(figsize=(12, 5.8))
    y = np.arange(len(comp))
    left = np.zeros(len(comp))
    colour = {g: CAT7[i % len(CAT7)] for i, g in enumerate(order)}
    for g in order:
        v = comp[g].to_numpy(float)
        ax.barh(y, v, left=left, height=0.66, color=colour[g], zorder=3,
                edgecolor=PAPER, linewidth=2)         # 2px surface gap between fills
        for yi, (vi, li) in enumerate(zip(v, left)):
            if vi >= 20:                              # label only where it fits
                ax.text(li + vi / 2, yi, f"{int(vi)}", ha="center", va="center",
                        fontsize=SMALL, color="#FFFFFE", fontweight="bold", zorder=4)
        left += v
    ax.set_yticks(y)
    ax.set_yticklabels([f"cluster {i}" for i in comp.index], fontsize=LAB - 3)
    ax.set_xticks([])
    ax.tick_params(length=0)
    legend(ax, [(g.replace("epigenetic regulator", "epigenetic"), colour[g])
                for g in order], ncol=4, y=-0.09, fontsize=SMALL - 1)
    fig.tight_layout()
    save(fig, "s10_cluster_composition")


# ================================================================== classifier
def f_classifier():
    s = pd.read_csv(HERE / "hypothesis1_out" / "classifier_scores_1536-d.csv")
    g = s.groupby("model").balanced_accuracy.agg(["mean", "std"]).sort_values("mean")
    pretty = {"majority guess": "majority guess", "sequence length only": "length only",
              "kNN, cosine (k=5)": "nearest neighbour", "logistic regression": "logistic",
              "linear SVM": "linear SVM", "kernel SVM (RBF)": "SVM (RBF)"}
    cols = [GREY if m in ("majority guess", "sequence length only") else BLUE
            for m in g.index]
    fig, ax = plt.subplots(figsize=(12, 5.4))
    y = np.arange(len(g))[::-1]
    b = ax.barh(y, g["mean"] * 100, height=0.62, color=cols, zorder=3,
                xerr=g["std"] * 100, error_kw=dict(ecolor=INK, elinewidth=2, capsize=6))
    for bar, m, sd in zip(b, g["mean"], g["std"]):
        ax.text(m * 100 + sd * 100 + 2.5, bar.get_y() + bar.get_height() / 2,
                f"{m * 100:.0f}%", va="center", fontsize=VAL, color=INK,
                fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([pretty.get(m, m) for m in g.index], fontsize=LAB - 2)
    ax.set_xticks([])
    ax.set_xlim(0, 108)
    ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, "s11_classifier")


def f_recall():
    r = pd.read_csv(HERE / "hypothesis1_out" / "per_class_recall.csv", index_col=0)
    r = r.drop(index=[i for i in r.index if i in
                      ("accuracy", "macro avg", "weighted avg")])
    r = r.sort_values("recall")
    names = [i.replace("epigenetic regulator", "epigenetic") for i in r.index]
    cols = [ORANGE if v < 0.7 else BLUE for v in r.recall]
    barh((r.recall * 100).tolist(), names, cols, "s12_recall_per_class",
         figsize=(12, 5.0), xmax=112)


# =================================================================== homology
def f_homology():
    c = json.loads((HERE / "hypothesis1_out" / "classification_results.json").read_text())
    h = c["homolog_analysis"]
    by = h["by_method"]

    def v(method, part):
        """Plain accuracy throughout: it is additive over the two groups, so the first
        two panels and the third are consistent with each other."""
        return by[method][part]["accuracy"] * 100

    panels = [
        (f"{h['n_with_homolog']} proteins\nwith a relative",
         [("sequence search", v("sequence_1nn", "with_homolog"), ORANGE),
          ("embedding", v("embedding_svm", "with_homolog"), BLUE)]),
        (f"{h['n_without_homolog']} proteins\nwith no relative",
         [("embedding", v("embedding_svm", "no_homolog"), BLUE),
          ("sequence search", v("sequence_1nn", "no_homolog"), ORANGE),
          ("biggest class", v("majority", "no_homolog"), GREY)]),
        ("all 720\nproteins",
         [("both together", v("hybrid", "all"), BLUE),
          ("embedding alone", v("embedding_svm", "all"), BLUE_D),
          ("sequence alone", v("sequence_1nn", "all"), ORANGE)]),
    ]
    nmax = max(len(rows) for _, rows in panels)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for ax, (head, rows) in zip(axes, panels):
        # count down from a common top so bars are the same thickness in every panel
        y = (nmax - 1) - np.arange(len(rows))
        vals = [r[1] for r in rows]
        b = ax.barh(y, vals, height=0.62, color=[r[2] for r in rows], zorder=3)
        ax.set_ylim(-0.7, nmax - 0.3)
        for bar, v in zip(b, vals):
            ax.text(v + 3, bar.get_y() + bar.get_height() / 2, f"{v:.0f}%", va="center",
                    fontsize=VAL, color=INK, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in rows], fontsize=LAB - 5)
        ax.set_xticks([])
        ax.set_xlim(0, 130)
        ax.tick_params(length=0)
        ax.set_title(head, fontsize=LAB - 4, color=MUTED, loc="left", pad=14,
                     linespacing=1.3)
    fig.tight_layout()
    save(fig, "s13_with_and_without_relatives")


def f_homolog_counts():
    c = json.loads((HERE / "hypothesis1_out" / "classification_results.json").read_text())
    h = c["homolog_analysis"]
    barh([h["n_with_homolog"], h["n_without_homolog"]],
         ["has a relative\nin the set", "has none"], [GREY, BLUE],
         "s14_how_many_have_relatives", fmt="{:.0f}", figsize=(11, 3.4), xmax=640)


# ===================================================================== padding
def f_padding_hist():
    emb = np.load(HERE / "hypothesis1_out" / "embeddings.npz")["emb"]

    def offdiag_cos(x):
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
        # Apple's BLAS raises FP flags on this matmul although every value is finite
        # and matches a float64 product to 2e-6, so the flags are not meaningful here
        with np.errstate(all="ignore"):
            c = np.clip(x @ x.T, -1, 1)
        iu = np.triu_indices(len(c), k=1)
        return c[iu]

    full = offdiag_cos(emb)
    half = offdiag_cos(emb[:, : emb.shape[1] // 2])

    fig, ax = plt.subplots(figsize=(12, 4.8))
    bins = np.linspace(-0.3, 1.0, 70)
    ax.hist(full, bins=bins, color=ORANGE, alpha=0.85, zorder=3,
            label="all 1536 numbers")
    ax.hist(half, bins=bins, color=BLUE, alpha=0.85, zorder=3,
            label="first 768 only")
    ax.set_xlabel("similarity between two proteins", fontsize=LAB - 2, labelpad=12)
    ax.set_yticks([])
    ax.tick_params(labelsize=SMALL + 2, length=0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.16)      # headroom for the two mean labels
    for v, c in ((full.mean(), ORANGE), (half.mean(), BLUE)):
        ax.axvline(v, color=c, lw=3, ls=(0, (4, 3)), zorder=4)
        ax.text(v, ax.get_ylim()[1] * 0.99, f"{v:.2f}", ha="center", va="top",
                fontsize=VAL - 2, color=c, fontweight="bold", zorder=6,
                bbox=dict(facecolor=PAPER, edgecolor="none", pad=3))
    ax.legend(frameon=False, fontsize=SMALL + 2, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    save(fig, "s15_padding_effect")


def f_padding_bars():
    r = json.loads((HERE / "hypothesis1_out" / "results.json").read_text())
    barh([r["n_short_one_segment"], r["n_long_two_segments"]],
         ["second half\nis padding", "uses both halves"], [ORANGE, BLUE],
         "s16_how_many_are_padded", fmt="{:.0f}", figsize=(11, 3.4), xmax=1050)


# ====================================================================== matrix
def f_matrix(segment_a=True, fname="s17_similarity_matrix"):
    emb = np.load(HERE / "hypothesis1_out" / "embeddings.npz")["emb"]
    lab = pd.read_csv(HERE / "hypothesis1_out" / "proteins_labelled.csv")
    keep = lab.group.notna() & (lab.group.astype(str).str.lower() != "unassigned")
    idx = np.where(keep.to_numpy())[0]
    sub = lab.iloc[idx].copy()
    sub["_row"] = idx
    sub = sub.sort_values(["group", "subgroup"], kind="stable", na_position="last")
    order = sub["_row"].to_numpy()

    x = emb[:, : emb.shape[1] // 2] if segment_a else emb
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    with np.errstate(all="ignore"):          # see the note in f_padding_hist
        cos = np.clip(x[order] @ x[order].T, -1, 1)

    groups = sub.group.to_numpy()
    edges, names, start = [], [], 0
    for i in range(1, len(groups) + 1):
        if i == len(groups) or groups[i] != groups[start]:
            edges.append(i)
            names.append((str(groups[start]), (start + i) / 2, i - start))
            start = i

    # dark = close, the same direction as the sequence-identity matrix, so the two
    # pictures can be read side by side without the colour meaning flipping
    lo, hi = np.percentile(cos, 2), np.percentile(cos, 99.5)
    cmap = LinearSegmentedColormap.from_list(
        "sim", ["#FFFFFE", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

    fig = plt.figure(figsize=(9.6, 8.6))
    ax = fig.add_axes([0.175, 0.045, 0.78, 0.93])
    im = ax.imshow(cos, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    for e in edges[:-1]:
        ax.axhline(e - 0.5, color="#B9B8B3", lw=1.2)
        ax.axvline(e - 0.5, color="#B9B8B3", lw=1.2)
    big = [(n.replace("epigenetic regulator", "epigenetic"), p)
           for n, p, k in names if k >= 45]
    ax.set_xticks([])
    ax.set_yticks([p for _, p in big])
    ax.set_yticklabels([n for n, _ in big], fontsize=LAB + 8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[lo, hi])
    cb.ax.set_yticklabels(["far apart", "close"], fontsize=SMALL + 8)
    cb.ax.tick_params(length=0)
    cb.outline.set_visible(False)
    save(fig, fname)


def f_sequence_matrix():
    """The same 751 proteins, ordered the same way, by sequence identity instead."""
    z = np.load(HERE / "hypothesis1_out" / "sequence_identity.npz")
    key = next((k for k in ("identity", "ident", "arr_0") if k in z.files), z.files[0])
    sim = z[key]
    lab = pd.read_csv(HERE / "hypothesis1_out" / "proteins_labelled.csv")
    if sim.shape[0] != len(lab):
        print(f"  (skipped s18: identity matrix is {sim.shape}, labels {len(lab)})")
        return
    keep = lab.group.notna() & (lab.group.astype(str).str.lower() != "unassigned")
    idx = np.where(keep.to_numpy())[0]
    sub = lab.iloc[idx].copy()
    sub["_row"] = idx
    sub = sub.sort_values(["group", "subgroup"], kind="stable", na_position="last")
    order = sub["_row"].to_numpy()
    m = sim[np.ix_(order, order)]

    groups = sub.group.to_numpy()
    edges, names, start = [], [], 0
    for i in range(1, len(groups) + 1):
        if i == len(groups) or groups[i] != groups[start]:
            edges.append(i)
            names.append((str(groups[start]), (start + i) / 2, i - start))
            start = i

    cmap = LinearSegmentedColormap.from_list(
        "seq", ["#FFFFFE", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig = plt.figure(figsize=(9.6, 8.6))
    ax = fig.add_axes([0.175, 0.045, 0.78, 0.93])
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    for e in edges[:-1]:
        ax.axhline(e - 0.5, color="#B9B8B3", lw=1.0)
        ax.axvline(e - 0.5, color="#B9B8B3", lw=1.0)
    big = [(n.replace("epigenetic regulator", "epigenetic"), p)
           for n, p, k in names if k >= 45]
    ax.set_xticks([])
    ax.set_yticks([p for _, p in big])
    ax.set_yticklabels([n for n, _ in big], fontsize=LAB + 8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["0%", "100%"], fontsize=SMALL + 8)
    cb.ax.tick_params(length=0)
    cb.outline.set_visible(False)
    save(fig, "s18_sequence_identity_matrix")


# =================================================================== molecules
def scaffold_ceiling(k=5, min_members=5):
    """The best 5-NN agreement the data allows, as a percentage.

    A molecule in a scaffold group of size m has only m-1 partners to find, so its own
    best possible score is min(m-1, k)/k. Groups of exactly five — 26 of the 87 — cap
    their members at 4/5. Averaged over the molecules in the test this is 96.5%, not
    100%, which is the honest top of the axis.
    """
    m = pd.read_csv(HERE / "molecular_out" / "molecules.csv")
    sc = m.scaffold.fillna("")            # ring-free molecules form one group, as in the test
    counts = sc.value_counts()
    sizes = sc.map(counts)[sc.isin(counts[counts >= min_members].index)]
    return float((np.minimum(sizes - 1, k) / k).mean() * 100)


def f_molecules():
    s = pd.read_csv(HERE / "molecular_out" / "scaffold_separation.csv")
    enc = s[s.space == "CheMLT-F encoder"].iloc[0]
    fps = s[s.space.str.startswith("Tanimoto")].sort_values("knn_agreement")
    rows = [("shuffled labels", enc.shuffle_chance * 100, GREY),
            ("encoder", enc.knn_agreement * 100, BLUE)]
    rows += [(sp.replace("Tanimoto ", ""), v * 100, ORANGE)
             for sp, v in zip(fps.space, fps.knn_agreement)]
    cap = scaffold_ceiling()
    barh([v for _, v, _ in rows], [n for n, _, _ in rows],
         [c for _, _, c in rows], "s19_molecules", figsize=(12, 6.6), xmax=104,
         height=0.6, gap=[0, 0, 0.25, 0, 0, 0, 0, 0],
         vline=(cap, f"best possible  {cap:.1f}%"))


def f_molecules_short():
    """The same comparison as s19, cut to three bars for a half-width slide slot."""
    s = pd.read_csv(HERE / "molecular_out" / "scaffold_separation.csv")
    enc = s[s.space == "CheMLT-F encoder"].iloc[0]
    best = s[s.space.str.startswith("Tanimoto")].sort_values("knn_agreement").iloc[-1]
    barh([enc.knn_agreement * 100, best.knn_agreement * 100, enc.shuffle_chance * 100],
         ["encoder", best.space.replace("Tanimoto ", "") + " fingerprint",
          "shuffled labels"],
         [BLUE, ORANGE, GREY], "s19b_molecules_short", figsize=(12, 4.0), xmax=100)


def f_molecule_setup():
    """The setup for the molecule test, as a table rather than prose.

    Not a chart: it replaces the Input/Output/Label/Baseline table, whose wording made a
    neighbour test look like a classification. The numbers in it are read from the same
    file the result chart uses, so the two slides cannot disagree.
    """
    s = pd.read_csv(HERE / "molecular_out" / "scaffold_separation.csv")
    enc = s[s.space == "CheMLT-F encoder"].iloc[0]
    n_fp = int(s.space.str.startswith("Tanimoto").sum())

    rows = [
        ("From molecule to numbers", "SMILES text becomes 768 numbers",
         "the frozen encoder — nothing is trained", BLUE),
        ("What we check", "the scaffold",
         "the core skeleton, once the side groups are stripped off", INK),
        ("The test", "the 5 nearest neighbours",
         "what share of them carry its scaffold?", INK),
        ("Baseline — classical", f"Tanimoto over {n_fp} fingerprints",
         "the molecule side’s MMseqs2 — the thing to beat", ORANGE),
        ("Baseline — chance", f"{enc.shuffle_chance * 100:.0f}%",
         "shuffle the scaffolds and run the identical test", MUTED),
    ]

    fig = plt.figure(figsize=(12, 6.9))
    ax = fig.add_axes([0.015, 0.015, 0.97, 0.97])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    rh, top, xv = 0.149, 1.0, 0.325
    for i, (lab, val, sub, col) in enumerate(rows):
        y = top - i * rh
        ax.plot([0, 1], [y, y], color=RULE, lw=1.3, solid_capstyle="butt")
        ax.text(0.012, y - rh * 0.5, lab, fontsize=21, color=MUTED, va="center")
        ax.text(xv, y - rh * 0.33, val, fontsize=25.5, color=col, va="center",
                fontweight="bold")
        ax.text(xv, y - rh * 0.72, sub, fontsize=18.5, color=MUTED, va="center")
    y_end = top - len(rows) * rh
    ax.plot([0, 1], [y_end, y_end], color=RULE, lw=1.3, solid_capstyle="butt")

    box_h, gap = 0.175, 0.055
    box_top = y_end - gap
    ax.add_patch(plt.Rectangle((0, box_top - box_h), 1, box_h,
                               facecolor="#F4F4EE", edgecolor="none", zorder=1))
    ax.text(0.5, box_top - box_h * 0.36,
            "Tanimoto   =   fragments in BOTH   ÷   fragments in EITHER",
            ha="center", va="center", fontsize=23, color=INK, fontweight="bold", zorder=2)
    ax.text(0.5, box_top - box_h * 0.74,
            "0 to 1  ·  chemists call 0.85 and above “the same chemical series”",
            ha="center", va="center", fontsize=18, color=MUTED, zorder=2)
    save(fig, "s25_molecule_setup")


def f_tightness():
    t = pd.read_csv(HERE / "hypothesis1_out" / "group_tightness.csv")
    t = t.sort_values("separation")
    names = [g.replace("epigenetic regulator", "epigenetic") for g in t.group]
    cols = [ORANGE if v < 0 else BLUE for v in t.separation]
    fig, ax = plt.subplots(figsize=(12, 5.4))
    y = np.arange(len(t))[::-1]
    b = ax.barh(y, t.separation, height=0.62, color=cols, zorder=3)
    for bar, v in zip(b, t.separation):
        ax.text(v + (0.012 if v >= 0 else -0.012), bar.get_y() + bar.get_height() / 2,
                f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=VAL - 2, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=LAB - 2)
    ax.set_xticks([])
    ax.set_xlim(-0.14, 0.40)
    ax.axvline(0, color=RULE, lw=1.6, zorder=2)
    ax.tick_params(length=0)
    fig.tight_layout()
    save(fig, "s20_class_tightness")


if __name__ == "__main__":
    print("[slide figures]  ->  figures/slides/")
    f_classes()
    f_pairs_per_class()
    f_sparsity()
    f_ligand_size()
    f_neighbours()
    f_annotations()
    f_subgroups()
    f_kinase()
    f_clustering()
    f_composition()
    f_cluster_contents()
    f_cluster_sweep()
    f_weight_vs_logp()
    f_scaffold_sizes()
    f_classifier()
    f_recall()
    f_homology()
    f_homolog_counts()
    f_padding_hist()
    f_padding_bars()
    f_matrix()
    f_sequence_matrix()
    f_molecules()
    f_molecules_short()
    f_molecule_setup()
    f_tightness()
