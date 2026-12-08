#!/usr/bin/env python
"""
Report and presentation figures for Hypothesis 1.

Every figure is rendered twice -- light for the written report, dark for the slide deck --
as 300 dpi PNG and as vector PDF. Colours come from a validated categorical palette; charts
that compare many classes at once use small multiples with one highlight hue plus grey
rather than seven competing colours, which is both the accessible choice and the one that
actually shows a single class clearly.

  01  class_projection      PCA of the protein map, one panel per class
  02  label_types           neighbour agreement per label type, against chance
  03  subgroups             subgroup separation inside each group, with both baselines
  04  classifiers           the model battery, 1536-d vs segment A
  05  confusion             where the classifier sends each class
  06  homology              sequence search vs embeddings, split by homolog availability
  07  segment_artefact      the padding/length artefact
  08  tightness             within-class vs to-the-rest similarity, per class
  09  molecular             encoder cosine vs Tanimoto, and scaffold agreement

Usage
  python figures.py                 # both themes, all figures
  python figures.py --theme dark
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROT = HERE / "hypothesis1_out"
MOL = HERE / "molecular_out"

# validated categorical slots (see dataviz palette reference); slot 1-3 clear the
# all-pairs gates in both modes, which is why no chart here uses more than three hues
THEMES = {
    "light": {
        "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#8d8c87",
        "grid": "#e3e2de", "s1": "#2a78d6", "s2": "#eb6834", "s3": "#1baf7a",
        "dim": "#d5d4d0", "ramp": ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#104281"],
    },
    "dark": {
        "surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#8d8c87",
        "grid": "#333330", "s1": "#3987e5", "s2": "#d95926", "s3": "#199e70",
        "dim": "#3a3a37", "ramp": ["#104281", "#184f95", "#256abf", "#3987e5", "#6da7ec", "#b7d3f6"],
    },
}


def style(theme: dict):
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": theme["surface"], "axes.facecolor": theme["surface"],
        "savefig.facecolor": theme["surface"], "text.color": theme["ink"],
        "axes.labelcolor": theme["ink2"], "xtick.color": theme["ink2"],
        "ytick.color": theme["ink2"], "axes.edgecolor": theme["grid"],
        "grid.color": theme["grid"], "axes.grid": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 11, "axes.titleweight": "bold",
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "legend.frameon": False,
    })


def save(fig, outdir: Path, name: str):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}")
    print(f"    {name}.png / .pdf")
    import matplotlib.pyplot as plt

    plt.close(fig)


def header(fig, title: str, subtitle: str, theme: dict):
    """Figure-level title block. Offsets are in inches, so the gap does not collapse
    on a short figure the way figure-fraction offsets do."""
    h = fig.get_size_inches()[1]
    fig.text(0.008, 1 - 0.30 / h, title, ha="left", va="top", fontsize=13,
             fontweight="bold", color=theme["ink"])
    if subtitle:
        fig.text(0.008, 1 - 0.62 / h, subtitle, ha="left", va="top", fontsize=8.5,
                 color=theme["muted"])
    fig.tight_layout(rect=[0, 0, 1, 1 - (1.00 if subtitle else 0.62) / h])


def titles(ax, title: str, subtitle: str = ""):
    """Title that states the finding, subtitle that states the method."""
    ax.set_title(title, loc="left", pad=16 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=8,
                color=ax.figure._theme["muted"], va="bottom")


def barlabels(ax, bars, values, theme, fmt="{:.3f}", pad=0.006):
    for b, v in zip(bars, values):
        ax.text(b.get_width() + pad, b.get_y() + b.get_height() / 2, fmt.format(v),
                va="center", ha="left", fontsize=8, color=theme["ink"])


# --------------------------------------------------------------------------
# 01  one panel per class
# --------------------------------------------------------------------------
def fig_class_projection(theme, outdir):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import normalize

    from sklearn.manifold import TSNE

    emb = np.load(PROT / "embeddings.npz")["emb"]
    lab = pd.read_csv(PROT / "proteins_labelled.csv")
    have = lab.group.notna() & (lab.group.astype(str).str.lower() != "unassigned")
    # segment A only: the padded second half is a constant block, and PCA of the full
    # 1536-d vector spends its first components separating long proteins from short ones
    x = normalize(emb[:, : emb.shape[1] // 2])
    xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=0,
              max_iter=1000).fit_transform(PCA(n_components=50, random_state=0).fit_transform(x))
    groups = lab.group[have].value_counts().index.tolist()

    ncol = 4
    nrow = int(np.ceil((len(groups) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.1 * nrow), sharex=True, sharey=True)
    fig._theme = theme
    axes = axes.ravel()

    axes[0].scatter(xy[:, 0], xy[:, 1], s=5, c=theme["dim"], linewidths=0, alpha=0.9)
    axes[0].set_title(f"all {int(have.sum())} labelled", loc="left", fontsize=9,
                      color=theme["ink2"], fontweight="normal")
    for ax, g in zip(axes[1:], groups):
        m = (lab.group == g).to_numpy()
        ax.scatter(xy[~m, 0], xy[~m, 1], s=4, c=theme["dim"], linewidths=0, alpha=0.75)
        ax.scatter(xy[m, 0], xy[m, 1], s=11, c=theme["s1"], linewidths=0.4,
                   edgecolors=theme["surface"])
        ax.set_title(f"{g}  ·  n={int(m.sum())}", loc="left", fontsize=9, color=theme["ink"])
    for ax in axes[len(groups) + 1:]:
        ax.set_visible(False)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")
        for s in ax.spines.values():
            s.set_visible(False)

    header(fig, "Each target class occupies its own region of the protein map",
           "t-SNE of the segment-A embeddings (the informative half). Grey = all other "
           "proteins. The evidence is the neighbour and classifier tests; this is the "
           "picture of it.", theme)
    save(fig, outdir, "01_class_projection")


# --------------------------------------------------------------------------
# 02  label types
# --------------------------------------------------------------------------
def fig_label_types(theme, outdir):
    import matplotlib.pyplot as plt

    t = pd.read_csv(PROT / "agreement_by_label_type.csv")
    t = t[t.k == 5].drop_duplicates("label_type")
    pretty = {"group": "7 target classes", "subgroup": "subgroups",
              "uniprot_family": "UniProt family", "pfam1": "Pfam domain",
              "ec3": "EC number, level 3"}
    t["name"] = t.label_type.map(pretty).fillna(t.label_type)
    t = t.sort_values("agreement_cosine")

    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    fig._theme = theme
    y = np.arange(len(t))
    bars = ax.barh(y, t.agreement_cosine, height=0.52, color=theme["s1"], zorder=3)
    barlabels(ax, bars, t.agreement_cosine.to_numpy(), theme)
    ax.scatter(t.chance, y, marker="|", s=330, linewidths=2.2, color=theme["ink"],
               zorder=5, label="label-shuffle chance")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{n}\n{c} classes · n={nn}" for n, c, nn
                        in zip(t.name, t.n_classes, t.n)], fontsize=8.5)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("share of the 5 nearest neighbours carrying the same label")
    ax.xaxis.grid(True, color=theme["grid"], lw=0.8, zorder=0)
    titles(ax, "The map encodes evolutionary family, not just the benchmark's classes",
           "Share of the 5 nearest neighbours with the same label, cosine distance")
    fig.tight_layout()
    save(fig, outdir, "02_label_types")


# --------------------------------------------------------------------------
# 03  subgroups inside each group
# --------------------------------------------------------------------------
def fig_subgroups(theme, outdir):
    import matplotlib.pyplot as plt

    t = pd.read_csv(PROT / "separation_by_group.csv")
    t = t[(t.level == "subgroup") & (t.embedding == "1536-d")].sort_values("knn_agreement")

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    fig._theme = theme
    y = np.arange(len(t))
    bars = ax.barh(y, t.knn_agreement, height=0.5, color=theme["s1"], zorder=3)
    barlabels(ax, bars, t.knn_agreement.to_numpy(), theme)
    ax.scatter(t.majority_baseline, y, marker="|", s=320, linewidths=2.2,
               color=theme["s2"], zorder=4, label="biggest subgroup's share")
    ax.scatter(t.shuffle_chance, y, marker="|", s=320, linewidths=2.2,
               color=theme["muted"], zorder=4, label="label-shuffle chance")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{g}\n{int(n)} proteins · {int(c)} subgroups"
                        for g, n, c in zip(t.group, t.n, t.n_classes)], fontsize=8.5)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("5-NN subgroup agreement, computed inside the group")
    ax.xaxis.grid(True, color=theme["grid"], lw=0.8, zorder=0)
    ax.legend(loc="lower right", fontsize=8, ncol=1)
    titles(ax, "Kinase groups separate; the GPCR number is mostly class A being 95% of GPCRs",
           "Both baselines shown, because a dominant subgroup inflates agreement on its own")
    fig.tight_layout()
    save(fig, outdir, "03_subgroups")


# --------------------------------------------------------------------------
# 04  classifier battery
# --------------------------------------------------------------------------
def fig_classifiers(theme, outdir):
    import matplotlib.pyplot as plt

    full = pd.read_csv(PROT / "classifier_scores_1536-d.csv").groupby("model").balanced_accuracy
    sega = pd.read_csv(PROT / "classifier_scores_segment_A.csv").groupby("model").balanced_accuracy
    t = pd.DataFrame({"full": full.mean(), "full_sd": full.std(),
                      "seg": sega.mean(), "seg_sd": sega.std()}).sort_values("full")

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    fig._theme = theme
    y = np.arange(len(t))
    h = 0.34
    b1 = ax.barh(y + h / 2 + 0.01, t.full, height=h, color=theme["s1"], zorder=3,
                 label="full 1536-d embedding")
    b2 = ax.barh(y - h / 2 - 0.01, t.seg, height=h, color=theme["s3"], zorder=3,
                 label="segment A only (768-d)")
    ax.errorbar(t.full, y + h / 2 + 0.01, xerr=t.full_sd, fmt="none",
                ecolor=theme["ink2"], elinewidth=1, capsize=2, zorder=4)
    ax.errorbar(t.seg, y - h / 2 - 0.01, xerr=t.seg_sd, fmt="none",
                ecolor=theme["ink2"], elinewidth=1, capsize=2, zorder=4)
    barlabels(ax, b1, t.full.to_numpy(), theme, pad=0.012)
    barlabels(ax, b2, t.seg.to_numpy(), theme, pad=0.012)
    ax.set_yticks(y)
    ax.set_yticklabels(t.index, fontsize=9)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("balanced accuracy · 3 × 5-fold, MMseqs2 30% clusters held out")
    ax.xaxis.grid(True, color=theme["grid"], lw=0.8, zorder=0)
    ax.legend(loc="lower right", fontsize=8.5)
    titles(ax, "Class information is linearly readable, and the padding half adds nothing",
           "Error bars are the spread across folds and repeats")
    fig.tight_layout()
    save(fig, outdir, "04_classifiers")


# --------------------------------------------------------------------------
# 05  confusion matrix
# --------------------------------------------------------------------------
def fig_confusion(theme, outdir):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    oof = pd.read_csv(PROT / "oof_predictions.csv")
    classes = sorted(oof.true.unique())
    m = pd.crosstab(oof.true, oof.predicted).reindex(index=classes, columns=classes,
                                                     fill_value=0)
    row = m.div(m.sum(axis=1), axis=0)
    cmap = LinearSegmentedColormap.from_list("seq", theme["ramp"])

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    fig._theme = theme
    im = ax.imshow(row.to_numpy(), cmap=cmap, vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            v = row.iat[i, j]
            if v < 0.005:
                continue
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color=theme["surface"] if v > 0.55 else theme["ink"])
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([f"{c}  (n={int(m.sum(axis=1)[c])})" for c in classes], fontsize=8.5)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true class")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label("share of the row", color=theme["ink2"], fontsize=8)
    cb.outline.set_visible(False)
    titles(ax, "Errors land in 'enzyme', the class the others overlap with",
           "Out-of-fold RBF SVM predictions, homologs held out · rows sum to 1")
    fig.tight_layout()
    save(fig, outdir, "05_confusion")


# --------------------------------------------------------------------------
# 06  sequence vs embeddings
# --------------------------------------------------------------------------
def fig_homology(theme, outdir):
    import matplotlib.pyplot as plt

    res = json.loads((PROT / "classification_results.json").read_text())
    h = res["homolog_analysis"]
    panels = [
        (f"has a homolog\n{h['n_with_homolog']} proteins",
         [("sequence 1-NN", h["with_homolog_sequence_1nn"], theme["s2"]),
          ("embedding 1-NN", h["with_homolog_embedding_1nn"], theme["s1"])]),
        (f"no homolog\n{h['n_without_homolog']} proteins",
         [("embedding SVM", h["no_homolog_svm_balanced"], theme["s1"]),
          ("guess biggest class", h["no_homolog_trivial_balanced"], theme["dim"])]),
        ("all proteins",
         [("hybrid", h["all_hybrid"], theme["s3"]),
          ("embedding SVM alone", h["all_svm"], theme["s1"])]),
    ]
    # not sharey: each panel compares a different pair of models
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4))
    fig._theme = theme
    for ax, (name, bars) in zip(axes, panels):
        labels = [b[0] for b in bars]
        vals = [b[1] for b in bars]
        cols = [b[2] for b in bars]
        yy = np.arange(len(bars))[::-1]
        bb = ax.barh(yy, vals, height=0.46, color=cols, zorder=3)
        barlabels(ax, bb, vals, theme, pad=0.015)
        ax.set_yticks(yy)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlim(0, 1.12)
        ax.set_title(name, loc="left", fontsize=9.5, color=theme["ink"])
        ax.xaxis.grid(True, color=theme["grid"], lw=0.8, zorder=0)
    axes[1].set_xlabel("balanced accuracy")
    header(fig, "Sequence search wins where a homolog exists — the embeddings carry the rest",
           "Homolog = another protein at ≥30% identity over ≥50% of the shorter sequence "
           "(MMseqs2). The hybrid uses sequence where it can, the embedding where it cannot.",
           theme)
    save(fig, outdir, "06_homology")


# --------------------------------------------------------------------------
# 07  the segment artefact
# --------------------------------------------------------------------------
def fig_segment_artefact(theme, outdir):
    import matplotlib.pyplot as plt

    emb = np.load(PROT / "embeddings.npz")["emb"]
    prot = pd.read_csv(PROT / "proteins.csv")
    norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    cos = norm @ norm.T
    np.fill_diagonal(cos, -np.inf)
    nn = np.argpartition(-cos, 5, axis=1)[:, :5]
    dens = np.take_along_axis(cos, nn, axis=1).mean(1)
    two = prot.uses_second_segment.to_numpy()

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8),
                                  gridspec_kw={"width_ratios": [2.1, 1]})
    fig._theme = theme
    ax.scatter(prot.length_aa[~two], dens[~two], s=12, c=theme["s1"], linewidths=0,
               alpha=0.65, label="one segment (≤512 tokens)")
    ax.scatter(prot.length_aa[two], dens[two], s=14, c=theme["s2"], linewidths=0,
               alpha=0.75, label="two segments (>512 tokens)")
    cut = prot.length_aa[two].min()
    ax.axvline(cut, color=theme["muted"], lw=1, ls=(0, (4, 3)))
    ax.text(cut * 1.06, ax.get_ylim()[0] + 0.02, f"second segment starts\n≈{int(cut)} aa",
            fontsize=8, color=theme["muted"])
    ax.set_xscale("log")
    ax.set_xlabel("protein length (aa, log scale)")
    ax.set_ylabel("mean cosine to the 5 nearest proteins")
    ax.xaxis.grid(True, color=theme["grid"], lw=0.8)
    ax.yaxis.grid(True, color=theme["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", fontsize=8.5)
    titles(ax, "Long proteins look sparse for a technical reason",
           "Each point is one protein")

    parts = [dens[~two], dens[two]]
    vp = ax2.violinplot(parts, vert=False, showextrema=False, widths=0.8)
    for body, col in zip(vp["bodies"], [theme["s1"], theme["s2"]]):
        body.set_facecolor(col)
        body.set_alpha(0.85)
        body.set_edgecolor(theme["surface"])
    for i, p in enumerate(parts, start=1):
        ax2.scatter([np.median(p)], [i], s=22, color=theme["surface"],
                    edgecolors=theme["ink"], zorder=4, linewidths=1.1)
        ax2.text(np.median(p), i + 0.26, f"median {np.median(p):.2f}", fontsize=8,
                 ha="center", color=theme["ink"])
    ax2.set_yticks([1, 2])
    ax2.set_yticklabels([f"one segment\nn={int((~two).sum())}",
                         f"two segments\nn={int(two.sum())}"], fontsize=8.5)
    ax2.set_xlabel("mean cosine to 5 nearest")
    ax2.xaxis.grid(True, color=theme["grid"], lw=0.8)
    ax2.set_axisbelow(True)
    titles(ax2, "A step, not a trend", "")
    fig.tight_layout()
    save(fig, outdir, "07_segment_artefact")


# --------------------------------------------------------------------------
# 08  tightness dumbbell
# --------------------------------------------------------------------------
def fig_tightness(theme, outdir):
    import matplotlib.pyplot as plt

    t = pd.read_csv(PROT / "group_tightness.csv").sort_values("separation")
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    fig._theme = theme
    y = np.arange(len(t))
    for yi, a, b in zip(y, t.mean_to_rest_cosine, t.mean_within_cosine):
        ax.plot([a, b], [yi, yi], color=theme["grid"], lw=2.4, zorder=2,
                solid_capstyle="round")
    ax.scatter(t.mean_to_rest_cosine, y, s=52, color=theme["dim"], zorder=3,
               edgecolors=theme["surface"], linewidths=1.2, label="to all other proteins")
    ax.scatter(t.mean_within_cosine, y, s=62, color=theme["s1"], zorder=4,
               edgecolors=theme["surface"], linewidths=1.2, label="within the class")
    for yi, a, b, sep in zip(y, t.mean_to_rest_cosine, t.mean_within_cosine, t.separation):
        # a negative gap puts the within-class dot on the left, so the label goes there too
        xx, ha = ((b + 0.016, "left") if sep >= 0 else (min(a, b) - 0.016, "right"))
        ax.text(xx, yi, f"{sep:+.3f}", va="center", ha=ha, fontsize=8,
                color=theme["s1"] if sep > 0 else theme["s2"])
    ax.set_yticks(y)
    ax.set_yticklabels([f"{g}  (n={int(n)})" for g, n in zip(t.group, t.n)], fontsize=9)
    ax.set_xlabel("mean cosine similarity")
    ax.set_xlim(0.38, 1.0)
    ax.xaxis.grid(True, color=theme["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8.5)
    titles(ax, "Nuclear receptors and GPCRs are tight; kinases are not a cloud at all",
           "Gap labelled at the right. Kinases sit closer to other proteins than to each other.")
    fig.tight_layout()
    save(fig, outdir, "08_tightness")


# --------------------------------------------------------------------------
# 09  molecular side
# --------------------------------------------------------------------------
def fig_molecular(theme, outdir):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    res = json.loads((MOL / "results.json").read_text())
    comp = pd.DataFrame(res["encoder_vs_tanimoto"]).sort_values("spearman_vs_encoder_cosine")
    scaff = pd.DataFrame(res["scaffold"])
    emb = np.load(MOL / "mol_embeddings.npz")["emb"]

    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    mol_df = pd.read_csv(MOL / "molecules.csv")
    mols = [Chem.MolFromSmiles(s) for s in mol_df.canonical_smiles]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m) for m in mols]

    rng = np.random.default_rng(0)
    i = rng.integers(0, len(mols), 120_000)
    j = rng.integers(0, len(mols), 120_000)
    ok = i != j
    i, j = i[ok], j[ok]
    norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    cos_pairs = np.einsum("ij,ij->i", norm[i], norm[j])
    tan_pairs = np.array([DataStructs.TanimotoSimilarity(fps[a], fps[b])
                          for a, b in zip(i, j)], dtype=np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.9),
                             gridspec_kw={"width_ratios": [1.15, 1, 1]})
    fig._theme = theme
    ax = axes[0]
    cmap = LinearSegmentedColormap.from_list("seq", theme["ramp"])
    hb = ax.hexbin(tan_pairs, cos_pairs, gridsize=46, bins="log", cmap=cmap,
                   mincnt=1, linewidths=0)
    ax.set_xlabel("Tanimoto similarity (ECFP4)")
    ax.set_ylabel("CheMLT-F encoder cosine")
    cb = fig.colorbar(hb, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("pairs (log)", fontsize=8, color=theme["ink2"])
    cb.outline.set_visible(False)
    titles(ax, "Related, but far from the same thing",
           f"{len(i):,} random ligand pairs · Spearman "
           f"{comp.set_index('fingerprint').loc['ECFP4', 'spearman_vs_encoder_cosine']:+.2f}")

    ax = axes[1]
    y = np.arange(len(comp))
    bars = ax.barh(y, comp.spearman_vs_encoder_cosine, height=0.5, color=theme["s1"], zorder=3)
    barlabels(ax, bars, comp.spearman_vs_encoder_cosine.to_numpy(), theme,
              fmt="{:+.2f}", pad=0.006)
    ax.set_yticks(y)
    ax.set_yticklabels(comp.fingerprint, fontsize=9)
    ax.set_xlim(0, 0.46)
    ax.set_xlabel("Spearman vs encoder cosine")
    ax.xaxis.grid(True, color=theme["grid"], lw=0.8, zorder=0)
    titles(ax, "Closest to circular fingerprints", "Which notion of similarity it resembles")

    ax = axes[2]
    s = scaff.sort_values("knn_agreement")
    y = np.arange(len(s))
    cols = [theme["s2"] if sp == "CheMLT-F encoder" else theme["s1"] for sp in s.space]
    bars = ax.barh(y, s.knn_agreement, height=0.52, color=cols, zorder=3)
    barlabels(ax, bars, s.knn_agreement.to_numpy(), theme, fmt="{:.2f}", pad=0.008)
    ax.set_yticks(y)
    ax.set_yticklabels([x.replace("Tanimoto ", "") for x in s.space], fontsize=9)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("5-NN scaffold agreement")
    ax.xaxis.grid(True, color=theme["grid"], lw=0.8, zorder=0)
    ax.axvline(s.shuffle_chance.iloc[0], color=theme["muted"], lw=1, ls=(0, (4, 3)))
    ax.text(s.shuffle_chance.iloc[0] + 0.015, -0.42,
            f"chance {s.shuffle_chance.iloc[0]:.3f}", fontsize=7.5, color=theme["muted"],
            va="center")
    titles(ax, "Fingerprints still group scaffolds better",
           f"{int(scaff.n.iloc[0])} ligands · {int(scaff.n_classes.iloc[0])} scaffolds")

    header(fig, "The molecular side repeats the protein result: the classical measure "
           "wins on its own ground",
           "CheMLT-F's SMILES encoder against Tanimoto over six fingerprints, "
           "with Bemis-Murcko scaffolds as the molecules' families", theme)
    save(fig, outdir, "09_molecular")


# --------------------------------------------------------------------------
# 12 / 13  what is in the dataset
# --------------------------------------------------------------------------
DATA = HERE / "dataset_out"


def fig_dataset_composition(theme, outdir):
    import matplotlib.pyplot as plt

    by_class = pd.read_csv(DATA / "targets_by_class.csv").sort_values("pairs")
    pairs = pd.read_csv(HERE / "BindingDB_5000_matched_pairs" / "pairs.csv")
    lab = pd.read_csv(HERE / "labels" / "protein_labels.csv").fillna("")
    lab["sequence"] = lab.sequence.astype(str).str.upper().str.strip()
    pairs["sequence"] = pairs.protein_sequence.astype(str).str.upper().str.strip()
    p = pairs.merge(lab[["sequence", "protein_name"]].drop_duplicates("sequence"),
                    on="sequence", how="left")
    per_target = p.groupby("sequence").ligand_inchikey.nunique()

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9),
                             gridspec_kw={"width_ratios": [1.25, 1, 1]})
    fig._theme = theme

    # A — pairs per class, with proteins as a second, lighter bar
    ax = axes[0]
    y = np.arange(len(by_class))
    b1 = ax.barh(y + 0.19, by_class.pairs, height=0.36, color=theme["s1"], zorder=3,
                 label="measured pairs")
    ax.barh(y - 0.19, by_class.proteins, height=0.36, color=theme["dim"], zorder=3,
            label="distinct proteins")
    barlabels(ax, b1, by_class.pairs.to_numpy(), theme, fmt="{:.0f}", pad=14)
    ax.set_yticks(y)
    ax.set_yticklabels(by_class.group, fontsize=8.5)
    ax.set_xlabel("count")
    ax.set_xlim(0, by_class.pairs.max() * 1.18)
    ax.xaxis.grid(True, color=theme["grid"], lw=0.8, zorder=0)
    ax.legend(loc="lower right", fontsize=8)
    titles(ax, "Kinases and enzymes dominate", "5,000 pairs · 985 proteins · 3,998 ligands")

    # B — the sparsity that Hypothesis 2 is about
    ax = axes[1]
    bins = np.logspace(0, np.log10(per_target.max() + 1), 26)
    ax.hist(per_target, bins=bins, color=theme["s1"], zorder=3)
    ax.set_xscale("log")
    med = per_target.median()
    ax.axvline(med, color=theme["s2"], lw=1.6, zorder=4)
    ax.text(med * 1.15, ax.get_ylim()[1] * 0.92, f"median {med:.0f} ligands",
            fontsize=8.5, color=theme["s2"])
    ax.text(0.97, 0.58, f"{int((per_target == 1).sum())} targets\nhave exactly one",
            transform=ax.transAxes, ha="right", fontsize=8.5, color=theme["ink2"])
    ax.set_xlabel("ligands measured against the target (log)")
    ax.set_ylabel("targets")
    ax.yaxis.grid(True, color=theme["grid"], lw=0.8, zorder=0)
    titles(ax, "Most targets are nearly unmeasured",
           "The sparsity Hypothesis 2 tries to turn into a confidence score")

    # C — the two endpoints are not interchangeable
    ax = axes[2]
    bins = np.linspace(2, 12, 42)
    # outlines, not alpha-blended fills: two translucent fills make a third colour that
    # means nothing, and the overlap here is almost total
    ax.hist(p.pKd_median.clip(2, 12), bins=bins, histtype="step", lw=2,
            color=theme["s1"], label="pKd", zorder=4)
    ax.hist(pairs.pIC50_median.clip(2, 12), bins=bins, histtype="step", lw=2,
            color=theme["s2"], label="pIC50", zorder=3)
    delta = (pairs.pKd_median - pairs.pIC50_median).median()
    ax.set_xlabel("affinity (p-value)")
    ax.set_ylabel("pairs")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.yaxis.grid(True, color=theme["grid"], lw=0.8, zorder=0)
    titles(ax, "Kd sits above IC50 for the same pair",
           f"median difference {delta:+.2f} log units — do not pool them")

    header(fig, "What is in the dataset",
           "BindingDB release 202611, matched Kd/IC50 pairs on single-chain targets", theme)
    save(fig, outdir, "12_dataset_composition")


def fig_ligand_space(theme, outdir):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    props = pd.read_csv(DATA / "ligand_properties.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
    fig._theme = theme

    # A — chemical space with the Lipinski corner marked
    ax = axes[0]
    cmap = LinearSegmentedColormap.from_list("seq", theme["ramp"])
    # drop the out-of-range tail from view rather than clipping it onto the edge, where a
    # pile-up column would read as a real spike; it is counted in the subtitle instead
    view = (props.MW <= 900) & props.logP.between(-6, 9)
    hb = ax.hexbin(props.MW[view], props.logP[view], gridsize=40, bins="log",
                   cmap=cmap, mincnt=1, linewidths=0)
    ax.axvline(500, color=theme["s2"], lw=1.2, ls=(0, (4, 3)))
    ax.axhline(5, color=theme["s2"], lw=1.2, ls=(0, (4, 3)))
    ax.text(510, -5.4, "Lipinski\nMW 500 / logP 5", fontsize=7.5, color=theme["s2"])
    ax.set_xlabel("molecular weight")
    ax.set_ylabel("cLogP")
    cb = fig.colorbar(hb, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("ligands (log)", fontsize=8, color=theme["ink2"])
    cb.outline.set_visible(False)
    titles(ax, "Drug-like, with a long tail",
           f"{(props.lipinski_violations == 0).mean():.0%} pass all four rules · "
           f"{int((~view).sum())} ligands lie outside this view, up to "
           f"{props.MW.max():.0f} Da")

    # B — how shallow the chemical series are
    ax = axes[1]
    counts = props.scaffold.value_counts()
    sizes = counts.value_counts().sort_index()
    ax.bar(sizes.index, sizes.values, color=theme["s1"], zorder=3, width=0.85)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("ligands sharing a scaffold")
    ax.set_ylabel("scaffolds")
    ax.yaxis.grid(True, color=theme["grid"], lw=0.8, zorder=0)
    ax.text(0.97, 0.9, f"{int((counts == 1).sum()):,} scaffolds\nhave one ligand\n\n"
                       f"{int((counts >= 5).sum())} have five or more\n"
                       f"— the scaffold test's set",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=theme["ink2"])
    titles(ax, "Chemical series are shallow",
           f"{props.scaffold.nunique():,} Bemis-Murcko scaffolds for {len(props):,} ligands")

    # C — ligand size per target class
    ax = axes[2]
    pairs = pd.read_csv(HERE / "BindingDB_5000_matched_pairs" / "pairs.csv")
    lab = pd.read_csv(HERE / "labels" / "protein_labels.csv").fillna("")
    lab["sequence"] = lab.sequence.astype(str).str.upper().str.strip()
    pairs["sequence"] = pairs.protein_sequence.astype(str).str.upper().str.strip()
    p = pairs.merge(lab[["sequence", "group"]].drop_duplicates("sequence"),
                    on="sequence", how="left")
    p = p.merge(props[["ligand_inchikey", "MW"]], on="ligand_inchikey", how="left")
    keep = p.group.notna() & (p.group != "") & (p.group != "unassigned")
    order = (p[keep].groupby("group").MW.median().sort_values())
    data = [p[keep & (p.group == g)].MW.dropna().clip(0, 1100).to_numpy() for g in order.index]
    vp = ax.violinplot(data, vert=False, showextrema=False, widths=0.85)
    for body in vp["bodies"]:
        body.set_facecolor(theme["s1"])
        body.set_alpha(0.8)
        body.set_edgecolor(theme["surface"])
    for i, (g, v) in enumerate(order.items(), start=1):
        ax.scatter([v], [i], s=24, color=theme["surface"], edgecolors=theme["ink"],
                   linewidths=1.1, zorder=4)
        ax.text(1120, i, f"{v:.0f}", va="center", fontsize=8, color=theme["ink"])
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels(order.index, fontsize=8.5)
    ax.set_xlabel("ligand molecular weight (clipped at 1100)")
    ax.set_xlim(0, 1250)
    ax.xaxis.grid(True, color=theme["grid"], lw=0.8)
    ax.set_axisbelow(True)
    titles(ax, "Nuclear-receptor and GPCR ligands are the largest", "Median marked")

    header(fig, "The ligands", "3,998 unique compounds, RDKit descriptors", theme)
    save(fig, outdir, "13_ligand_space")


# --------------------------------------------------------------------------
# 10 / 11  one level down: the groups inside a single class
# --------------------------------------------------------------------------
def _subset(group_name: str, min_members: int):
    """Embeddings, labels and the within-class cosine matrix for one target class."""
    from sklearn.preprocessing import normalize

    emb = np.load(PROT / "embeddings.npz")["emb"]
    lab = pd.read_csv(PROT / "proteins_labelled.csv")
    m = (lab.group == group_name) & lab.subgroup.notna()
    idx = np.where(m.to_numpy())[0]
    sub = lab.iloc[idx].copy()
    counts = sub.subgroup.value_counts()
    keep = sub.subgroup.isin(counts[counts >= min_members].index).to_numpy()
    idx, sub = idx[keep], sub[keep].reset_index(drop=True)
    # segment A only, same reason as figure 01
    x = normalize(emb[idx, : emb.shape[1] // 2])
    cos = x @ x.T
    return x, sub, cos


def fig_kinase_groups(theme, outdir, group_name="kinase", min_members=5):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    x, sub, _ = _subset(group_name, min_members)
    n_comp = min(30, x.shape[0] - 1, x.shape[1])
    xy = TSNE(n_components=2, perplexity=20, init="pca", random_state=0,
              max_iter=1000).fit_transform(PCA(n_components=n_comp, random_state=0).fit_transform(x))
    names = sub.subgroup.value_counts().index.tolist()

    # pick the column count that leaves the fewest blank cells
    total = len(names) + 1
    ncol = min((4, 3), key=lambda c: (-(total % c == 0), c * int(np.ceil(total / c)) - total))
    nrow = int(np.ceil(total / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.1 * nrow), sharex=True, sharey=True)
    fig._theme = theme
    axes = axes.ravel()
    axes[0].scatter(xy[:, 0], xy[:, 1], s=9, c=theme["dim"], linewidths=0)
    axes[0].set_title(f"all {len(sub)} {group_name}s", loc="left", fontsize=9,
                      color=theme["ink2"], fontweight="normal")
    for ax, g in zip(axes[1:], names):
        m = (sub.subgroup == g).to_numpy()
        ax.scatter(xy[~m, 0], xy[~m, 1], s=7, c=theme["dim"], linewidths=0, alpha=0.8)
        ax.scatter(xy[m, 0], xy[m, 1], s=20, c=theme["s1"], linewidths=0.4,
                   edgecolors=theme["surface"])
        ax.set_title(f"{g}  ·  n={int(m.sum())}", loc="left", fontsize=9, color=theme["ink"])
    for ax in axes[len(names) + 1:]:
        ax.set_visible(False)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal", adjustable="box")
        for s in ax.spines.values():
            s.set_visible(False)
    header(fig, f"Inside the kinases, the Manning groups separate too",
           f"t-SNE of the {len(sub)} {group_name}s alone — the map is rebuilt within the "
           f"class, so this is structure below the level figure 01 shows. "
           f"Groups with fewer than {min_members} members are left out.", theme)
    save(fig, outdir, f"10_{group_name}_groups")


def fig_kinase_agreement(theme, outdir, group_name="kinase", min_members=5, k=5):
    import matplotlib.pyplot as plt

    _, sub, cos = _subset(group_name, min_members)
    labels = sub.subgroup.to_numpy()
    c = cos.copy()
    np.fill_diagonal(c, -np.inf)
    nn = np.argpartition(-c, kth=k - 1, axis=1)[:, :k]
    same = (labels[nn] == labels[:, None]).mean(axis=1)

    rng = np.random.default_rng(0)
    rows = []
    for g in np.unique(labels):
        m = labels == g
        shuffles = [float((rng.permutation(labels)[nn[m]] == g).mean()) for _ in range(200)]
        rows.append({"subgroup": g, "n": int(m.sum()), "agreement": float(same[m].mean()),
                     "chance": float(np.mean(shuffles))})
    t = pd.DataFrame(rows).sort_values("agreement")

    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    fig._theme = theme
    y = np.arange(len(t))
    bars = ax.barh(y, t.agreement, height=0.52, color=theme["s1"], zorder=3)
    barlabels(ax, bars, t.agreement.to_numpy(), theme, fmt="{:.2f}", pad=0.008)
    ax.scatter(t.chance, y, marker="|", s=330, linewidths=2.2, color=theme["ink"],
               zorder=5, label="label-shuffle chance")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{g}  (n={n})" for g, n in zip(t.subgroup, t.n)], fontsize=9)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(f"share of each kinase's {k} nearest kinases in the same group")
    ax.xaxis.grid(True, color=theme["grid"], lw=0.8, zorder=0)
    ax.legend(loc="lower right", fontsize=8.5)
    titles(ax, "Every Manning group lands far above chance, even 7-member CK1",
           "Neighbours searched among kinases only — structure inside the class, not the "
           "kinase/non-kinase split. 'other/unassigned' is a catch-all bin, hence last.")
    fig.tight_layout()
    save(fig, outdir, f"11_{group_name}_group_agreement")


FIGURES = [fig_class_projection, fig_label_types, fig_subgroups, fig_classifiers,
           fig_confusion, fig_homology, fig_segment_artefact, fig_tightness, fig_molecular,
           fig_kinase_groups, fig_kinase_agreement,
           fig_dataset_composition, fig_ligand_space]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme", choices=["light", "dark", "both"], default="both")
    ap.add_argument("--outdir", type=Path, default=HERE / "figures")
    ap.add_argument("--only", default=None, help="substring of the figure function name")
    args = ap.parse_args()

    wanted = ["light", "dark"] if args.theme == "both" else [args.theme]
    for name in wanted:
        theme = THEMES[name]
        style(theme)
        print(f"[{name}]")
        for fn in FIGURES:
            if args.only and args.only not in fn.__name__:
                continue
            fn(theme, args.outdir / name)


if __name__ == "__main__":
    main()
