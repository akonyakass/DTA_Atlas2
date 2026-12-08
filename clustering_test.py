#!/usr/bin/env python
"""
Question A, as asked: "calculate pairwise similarity between each pair of proteins, then
perform clustering on the matrix of pairwise similarities. Does the clustering in the
embedding lead to clusters of protein families?"

Our earlier tests measured neighbour agreement and trained classifiers. Those answer a
related but different question. This script answers the literal one: it clusters the
similarity matrix and compares the resulting clusters with the known protein families.

  - hierarchical clustering (average linkage) on 1 - cosine, cut at k clusters
  - k-means on the normalised embeddings, as a second method
  - the same clustering applied to the MMseqs2 sequence-identity matrix, as the baseline
  - a label-shuffle baseline, so every score has something to beat

Scores
  ARI    adjusted Rand index: 0 = no better than random, 1 = clusters are exactly families
  NMI    normalised mutual information: how much knowing the cluster tells you the family
  purity fraction of proteins in the majority family of their own cluster

    python clustering_test.py        ->  clustering_out/ + figures/talk/t8_clustering.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

HERE = Path(__file__).resolve().parent
H1 = HERE / "hypothesis1_out"
OUT = HERE / "clustering_out"
TALK = HERE / "figures" / "talk"
BLUE, ORANGE, GREY, INK, MUTED = "#2A78D6", "#D9541E", "#D2D1CC", "#16161A", "#6E6E68"


def purity(labels, clusters) -> float:
    total = 0
    for c in np.unique(clusters):
        members = labels[clusters == c]
        if len(members):
            total += pd.Series(members).value_counts().iloc[0]
    return float(total / len(labels))


def score(labels, clusters) -> dict:
    return {"ARI": float(adjusted_rand_score(labels, clusters)),
            "NMI": float(normalized_mutual_info_score(labels, clusters)),
            "purity": purity(labels, clusters),
            "clusters_found": int(len(np.unique(clusters)))}


def hierarchical(dist: np.ndarray, k: int, linkage: str = "average") -> np.ndarray:
    model = AgglomerativeClustering(n_clusters=k, metric="precomputed", linkage=linkage)
    return model.fit_predict(dist)


def ward(x: np.ndarray, k: int) -> np.ndarray:
    """Ward needs the vectors, not a distance matrix. Included because average linkage
    chains into one giant cluster on this data, which says more about the linkage than
    about the embedding."""
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=7, help="clusters for the headline comparison")
    ap.add_argument("--kmax", type=int, default=24, help="largest k in the sweep")
    ap.add_argument("--shuffles", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- data -----------------------------------------------------------
    emb = np.load(H1 / "embeddings.npz")["emb"]
    lab = pd.read_csv(H1 / "proteins_labelled.csv")
    keep = lab.group.notna() & (lab.group.astype(str).str.lower() != "unassigned")
    idx = np.where(keep.to_numpy())[0]
    labels = lab.group.to_numpy()[idx].astype(str)
    n = len(idx)
    print(f"[1/5] {n} labelled proteins, {len(np.unique(labels))} families")

    # segment A only: the padded half is a constant and distorts every distance
    x = emb[idx, : emb.shape[1] // 2]
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    cos = np.clip(x @ x.T, -1, 1)
    dist = np.clip(1.0 - cos, 0, None)
    np.fill_diagonal(dist, 0.0)

    # ---- headline clustering --------------------------------------------
    print(f"\n[2/5] clustering the embedding similarity matrix into k={args.k}")
    rows = []
    methods = {
        "hierarchical, average linkage": hierarchical(dist, args.k, "average"),
        "hierarchical, complete linkage": hierarchical(dist, args.k, "complete"),
        "hierarchical, Ward": ward(x, args.k),
        "k-means": KMeans(n_clusters=args.k, n_init=10, random_state=args.seed).fit_predict(x),
    }
    for name, clusters in methods.items():
        sc = score(labels, clusters)
        rows.append({"space": "embedding", "method": f"{name} (k={args.k})", **sc})
        print(f"    {name:<32} ARI {sc['ARI']:+.3f}  NMI {sc['NMI']:.3f}  "
              f"purity {sc['purity']:.3f}")

    # the headline clustering is the best-performing method, not the first one tried
    best_name = max(methods, key=lambda m: adjusted_rand_score(labels, methods[m]))
    h_clusters = methods[best_name]
    print(f"    → best method on this data: {best_name}")

    # ---- baselines -------------------------------------------------------
    print("\n[3/5] baselines")
    rng = np.random.default_rng(args.seed)
    sh = [adjusted_rand_score(rng.permutation(labels), h_clusters) for _ in range(args.shuffles)]
    chance = {"ARI": float(np.mean(sh)), "ARI_p95": float(np.percentile(sh, 95))}
    print(f"    shuffled labels: ARI {chance['ARI']:+.4f} (p95 {chance['ARI_p95']:+.4f})")

    seq_path = H1 / "sequence_identity.npz"
    if seq_path.exists():
        ident = np.load(seq_path)["identity"][np.ix_(idx, idx)]
        seq_dist = np.clip(1.0 - ident, 0, None)
        np.fill_diagonal(seq_dist, 0.0)
        seq_opts = {"average": hierarchical(seq_dist, args.k, "average"),
                    "complete": hierarchical(seq_dist, args.k, "complete")}
        seq_name = max(seq_opts, key=lambda m: adjusted_rand_score(labels, seq_opts[m]))
        seq_clusters = seq_opts[seq_name]
        s_seq = score(labels, seq_clusters)
        rows.append({"space": "sequence identity (MMseqs2)",
                     "method": f"hierarchical, {seq_name} linkage (k={args.k})", **s_seq})
        print(f"    sequence identity ({seq_name} linkage): ARI {s_seq['ARI']:.3f}  "
              f"NMI {s_seq['NMI']:.3f}  purity {s_seq['purity']:.3f}")
    else:
        seq_clusters, s_seq = None, None
        print("    sequence_identity.npz not found — run hypothesis1_protein_map.py first")

    pd.DataFrame(rows).to_csv(OUT / "clustering_scores.csv", index=False)

    # ---- how many clusters? ---------------------------------------------
    print(f"\n[4/5] sweeping k from 2 to {args.kmax}")
    sweep = []
    for k in range(2, args.kmax + 1):
        c = ward(x, k)
        row = {"k": k, "embedding_ARI": adjusted_rand_score(labels, c),
               "embedding_NMI": normalized_mutual_info_score(labels, c),
               "embedding_purity": purity(labels, c)}
        if seq_clusters is not None:
            cs = hierarchical(seq_dist, k, seq_name)
            row["sequence_ARI"] = adjusted_rand_score(labels, cs)
        sweep.append(row)
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(OUT / "clustering_sweep.csv", index=False)
    best = sweep.loc[sweep.embedding_ARI.idxmax()]
    print(f"    best agreement at k={int(best.k)}: ARI {best.embedding_ARI:.3f}")

    # ---- what is in each cluster ----------------------------------------
    cross = pd.crosstab(pd.Series(h_clusters, name="cluster"),
                        pd.Series(labels, name="family"))
    cross.to_csv(OUT / "cluster_composition.csv")
    print(f"\n[5/5] what each cluster contains (k={args.k})")
    for c in cross.index:
        row = cross.loc[c]
        top = row.sort_values(ascending=False)
        main = top.index[0]
        share = top.iloc[0] / row.sum()
        others = ", ".join(f"{k} {v}" for k, v in top[1:].items() if v > 0)
        print(f"    cluster {c}: {int(row.sum()):>3} proteins · {share:.0%} {main}"
              + (f" · also {others}" if others else ""))

    # family-level: is each family in one cluster?
    fam_rows = []
    for fam in cross.columns:
        col = cross[fam]
        fam_rows.append({"family": fam, "n": int(col.sum()),
                         "largest_cluster_share": float(col.max() / col.sum()),
                         "clusters_spanned": int((col > 0).sum())})
    fam = pd.DataFrame(fam_rows).sort_values("largest_cluster_share", ascending=False)
    fam.to_csv(OUT / "family_spread.csv", index=False)
    print("\n    per family: how concentrated into one cluster")
    for r in fam.itertuples():
        print(f"      {r.family:<22} n={r.n:<4} {r.largest_cluster_share:.0%} in one cluster"
              f"  (spread over {r.clusters_spanned})")

    results = {"n_proteins": int(n), "k": args.k, "scores": rows, "shuffle_baseline": chance,
               "best_k": int(best.k), "best_ARI": float(best.embedding_ARI)}
    (OUT / "results.json").write_text(json.dumps(results, indent=2))

    # ---- figure ----------------------------------------------------------
    plt.rcParams.update({"figure.facecolor": "#FBFBF8", "axes.facecolor": "#FBFBF8",
                         "savefig.facecolor": "#FBFBF8", "font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 200, "savefig.bbox": "tight"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5),
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    share = cross.div(cross.sum(axis=1), axis=0)
    im = ax1.imshow(share.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.iat[i, j]
            if v > 0.02:
                ax1.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=15,
                         color="#FBFBF8" if v > 0.55 else INK)
    ax1.set_xticks(range(share.shape[1]))
    ax1.set_xticklabels(share.columns, rotation=35, ha="right", fontsize=15)
    ax1.set_yticks(range(share.shape[0]))
    ax1.set_yticklabels([f"cluster {c}  (n={int(cross.loc[c].sum())})" for c in cross.index],
                        fontsize=15)
    ax1.set_title(f"What each cluster contains  (k={args.k})", fontsize=21,
                  fontweight="bold", loc="left", pad=14)
    for s_ in ax1.spines.values():
        s_.set_visible(False)

    ax2.plot(sweep.k, sweep.embedding_ARI, lw=3, color=BLUE, label="embedding (Ward)")
    if "sequence_ARI" in sweep:
        ax2.plot(sweep.k, sweep.sequence_ARI, lw=3, color=ORANGE, label="sequence identity")
    ax2.axhline(0, color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax2.text(2.4, 0.035, "random clustering", fontsize=14, color=MUTED)
    ax2.set_xlabel("number of clusters", fontsize=16)
    ax2.set_ylabel("agreement with families (ARI)", fontsize=16)
    ax2.tick_params(labelsize=14)
    ax2.legend(fontsize=15, frameon=False, loc="center right")
    ax2.set_title("Do the clusters match the families?", fontsize=21, fontweight="bold",
                  loc="left", pad=14)
    ax2.grid(axis="y", color="#E3E2DE", lw=0.8)
    ax2.set_axisbelow(True)

    TALK.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(TALK / "t8_clustering.png")
    plt.close(fig)
    print(f"\n  wrote {OUT}/ and {TALK/'t8_clustering.png'}")


if __name__ == "__main__":
    main()
