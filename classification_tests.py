#!/usr/bin/env python
"""
The Week-11 classifier battery, re-run on the new BindingDB set.

Reads the embeddings written by hypothesis1_protein_map.py and the labels written by
build_labels.py, then reproduces:

  slide 7 / 18   can a classifier recover the groups when homologs are held out?
                 majority, sequence length only, kNN (cosine), logistic regression,
                 linear SVM, kernel SVM (RBF) -- balanced accuracy, repeated 5-fold,
                 grouped by MMseqs2 clusters at 30% identity so no cluster is split
                 across the train/test boundary
  slide 8 / 20   where it fails: per-class recall
  slide 10       sequence search vs the embeddings, with close homologs removed:
                 sequence 1-NN, embedding 1-NN, SVM, and the hybrid (use the sequence
                 neighbour when a homolog exists, fall back to the embedding SVM)

Every model is scored on the same folds, and the split is built first, before any
fitting, so nothing leaks. Numbers are reported for the full 1536-d embedding and for
segment A alone, since half the 1536-d vector is a padding constant.

Usage
  python classification_tests.py
  python classification_tests.py --identity 0.3 --repeats 3
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# homology-aware splitting
# --------------------------------------------------------------------------
def mmseqs_clusters(sequences: pd.Series, workdir: Path, identity: float, coverage: float):
    """Cluster at `identity`; the cluster id is the group a fold may not split."""
    exe = shutil.which("mmseqs")
    if exe is None:
        return None
    workdir.mkdir(parents=True, exist_ok=True)
    fasta = workdir / "seqs.fasta"
    with fasta.open("w") as fh:
        for i, s in enumerate(sequences):
            fh.write(f">{i}\n{s}\n")
    # easy-cluster is a shell workflow, so an absolute path containing a space
    # ("dta atlas 2") gets word-split; run it from inside workdir with bare names
    cmd = [exe, "easy-cluster", "seqs.fasta", "clu", "tmp",
           "--min-seq-id", str(identity), "-c", str(coverage), "--cov-mode", "0"]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=workdir)
    if proc.returncode != 0:
        print(f"  mmseqs easy-cluster failed:\n{proc.stderr[-800:]}")
        return None
    tsv = workdir / "clu_cluster.tsv"
    table = pd.read_csv(tsv, sep="\t", header=None, names=["rep", "member"])
    rep_of = dict(zip(table.member.astype(int), table.rep.astype(int)))
    groups = np.array([rep_of.get(i, i) for i in range(len(sequences))])
    print(f"  MMseqs2: {len(np.unique(groups))} clusters at {identity:.0%} identity "
          f"for {len(sequences)} proteins")
    return groups


def kmer_clusters(sequences: pd.Series, threshold: float = 0.3, k: int = 3):
    """Fallback when mmseqs is absent: single-linkage on 3-mer Jaccard similarity.

    This is a cruder notion of 'related' than an alignment, so it is reported as such --
    it keeps obvious homologs together, which is the point of the split, but the identity
    threshold is not comparable to MMseqs2's.
    """
    sets = [set(s[i : i + k] for i in range(len(s) - k + 1)) for s in sequences]
    n = len(sets)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            inter = len(sets[i] & sets[j])
            if inter == 0:
                continue
            if inter / len(sets[i] | sets[j]) >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    groups = np.array([find(i) for i in range(n)])
    print(f"  fallback 3-mer clustering: {len(np.unique(groups))} clusters "
          f"(mmseqs not installed, thresholds are NOT comparable)")
    return groups


# --------------------------------------------------------------------------
# the battery
# --------------------------------------------------------------------------
def run_models(emb: np.ndarray, labels: np.ndarray, groups: np.ndarray,
               lengths: np.ndarray, repeats: int, seed: int) -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import normalize
    from sklearn.svm import SVC

    x = normalize(emb)                      # cosine geometry
    x_len = lengths.reshape(-1, 1).astype(float)

    def models():
        return {
            "majority guess": None,
            "sequence length only": ("len", LogisticRegression(max_iter=2000, class_weight="balanced")),
            "kNN, cosine (k=5)": ("emb", KNeighborsClassifier(n_neighbors=5, metric="cosine")),
            "logistic regression": ("emb", LogisticRegression(max_iter=3000, class_weight="balanced")),
            "linear SVM": ("emb", SVC(kernel="linear", class_weight="balanced")),
            "kernel SVM (RBF)": ("emb", SVC(kernel="rbf", class_weight="balanced")),
        }

    rows = []
    for rep in range(repeats):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + rep)
        for fold, (tr, te) in enumerate(splitter.split(x, labels, groups)):
            for name, spec in models().items():
                if spec is None:
                    vals, counts = np.unique(labels[tr], return_counts=True)
                    pred = np.full(len(te), vals[counts.argmax()])
                else:
                    which, model = spec
                    data = x if which == "emb" else x_len
                    model.fit(data[tr], labels[tr])
                    pred = model.predict(data[te])
                rows.append({"model": name, "repeat": rep, "fold": fold,
                             "balanced_accuracy": balanced_accuracy_score(labels[te], pred)})
    return pd.DataFrame(rows)


def per_class_recall(emb: np.ndarray, labels: np.ndarray, groups: np.ndarray, seed: int):
    from sklearn.metrics import classification_report
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import normalize
    from sklearn.svm import SVC

    x = normalize(emb)
    pred = np.empty_like(labels)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in splitter.split(x, labels, groups):
        model = SVC(kernel="rbf", class_weight="balanced").fit(x[tr], labels[tr])
        pred[te] = model.predict(x[te])
    report = classification_report(labels, pred, output_dict=True, zero_division=0)
    return pd.DataFrame(report).T, pred


def homolog_split_analysis(emb: np.ndarray, labels: np.ndarray, sequences: pd.Series,
                           workdir: Path, identity: float, seed: int):
    """Slide 10: who wins where. Needs an all-vs-all identity matrix, so mmseqs only."""
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import normalize
    from sklearn.svm import SVC

    # identical settings to the neighbour analysis, including the coverage filter
    from hypothesis1_protein_map import mmseqs_identity_matrix

    if shutil.which("mmseqs") is None:
        print("  mmseqs absent: skipping the homolog-removed comparison")
        return None
    frame = pd.DataFrame({"protein_idx": range(len(sequences)),
                          "sequence": sequences.to_numpy()})
    ident = mmseqs_identity_matrix(frame, workdir)
    if ident is None:
        return None
    ident = ident.copy()
    np.fill_diagonal(ident, -1.0)

    best_ident = ident.max(1)
    seq_nn = ident.argmax(1)
    has_homolog = best_ident >= identity

    x = normalize(emb)
    cos = x @ x.T
    np.fill_diagonal(cos, -np.inf)
    emb_nn = cos.argmax(1)

    # out-of-fold SVM predictions, homology-grouped folds, so the hybrid is honest
    groups = mmseqs_clusters(sequences, workdir / "clusters", identity, 0.8)
    if groups is None:
        groups = kmer_clusters(sequences)
    svm_pred = np.empty_like(labels)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for tr, te in splitter.split(x, labels, groups):
        svm_pred[te] = SVC(kernel="rbf", class_weight="balanced").fit(x[tr], labels[tr]).predict(x[te])

    hybrid = np.where(has_homolog, labels[seq_nn], svm_pred)
    majority = pd.Series(labels).value_counts().idxmax()
    out = {
        "identity_threshold": identity,
        "n_with_homolog": int(has_homolog.sum()),
        "n_without_homolog": int((~has_homolog).sum()),
        "with_homolog_sequence_1nn": float(balanced_accuracy_score(
            labels[has_homolog], labels[seq_nn][has_homolog])) if has_homolog.any() else float("nan"),
        "with_homolog_embedding_1nn": float(balanced_accuracy_score(
            labels[has_homolog], labels[emb_nn][has_homolog])) if has_homolog.any() else float("nan"),
        # both metrics, for both models: balanced accuracy is the headline, plain accuracy
        # is what a 'just guess the biggest class' fallback is usually quoted with
        "no_homolog_svm_balanced": float(balanced_accuracy_score(
            labels[~has_homolog], svm_pred[~has_homolog])) if (~has_homolog).any() else float("nan"),
        "no_homolog_svm_accuracy": float(np.mean(svm_pred[~has_homolog] == labels[~has_homolog]))
        if (~has_homolog).any() else float("nan"),
        "no_homolog_trivial_balanced": float(balanced_accuracy_score(
            labels[~has_homolog], np.full((~has_homolog).sum(), majority)))
        if (~has_homolog).any() else float("nan"),
        "no_homolog_trivial_accuracy": float(np.mean(labels[~has_homolog] == majority))
        if (~has_homolog).any() else float("nan"),
        "all_hybrid": float(balanced_accuracy_score(labels, hybrid)),
        "all_svm": float(balanced_accuracy_score(labels, svm_pred)),
    }

    # every method on every subset, in both metrics, so that nothing downstream has to
    # pick one and nothing quotes a subset figure in one metric beside a whole-set figure
    # in the other. Plain accuracy is additive over the two groups; balanced accuracy is
    # not, because the class mix differs between them.
    methods = {
        "sequence_1nn": labels[seq_nn],
        "embedding_1nn": labels[emb_nn],
        "embedding_svm": svm_pred,
        "hybrid": hybrid,
        "majority": np.full(len(labels), majority),
    }
    subsets = {"with_homolog": has_homolog, "no_homolog": ~has_homolog,
               "all": np.ones(len(labels), bool)}
    out["by_method"] = {
        name: {part: {"accuracy": float(np.mean(pred[m] == labels[m])),
                      "balanced": float(balanced_accuracy_score(labels[m], pred[m])),
                      "n": int(m.sum())}
               for part, m in subsets.items()}
        for name, pred in methods.items()}
    print("\n  close homologs removed (slide 10)")
    print(f"    {out['n_with_homolog']} proteins have a homolog at >={identity:.0%} identity, "
          f"{out['n_without_homolog']} do not")
    print(f"    with a homolog : sequence 1-NN {out['with_homolog_sequence_1nn']:.3f}   "
          f"embedding 1-NN {out['with_homolog_embedding_1nn']:.3f}")
    print(f"    without        : SVM {out['no_homolog_svm_balanced']:.3f} balanced / "
          f"{out['no_homolog_svm_accuracy']:.3f} accuracy   "
          f"guess '{majority}' {out['no_homolog_trivial_balanced']:.3f} / "
          f"{out['no_homolog_trivial_accuracy']:.3f}")
    print(f"    all proteins   : hybrid {out['all_hybrid']:.3f}   SVM alone {out['all_svm']:.3f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embeddings", type=Path, default=HERE / "hypothesis1_out" / "embeddings.npz")
    ap.add_argument("--proteins", type=Path, default=HERE / "hypothesis1_out" / "proteins.csv")
    ap.add_argument("--labels", type=Path, default=HERE / "labels" / "protein_labels.csv")
    ap.add_argument("--outdir", type=Path, default=HERE / "hypothesis1_out")
    ap.add_argument("--identity", type=float, default=0.3)
    ap.add_argument("--coverage", type=float, default=0.8)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-class", type=int, default=10,
                    help="drop classes with fewer members (a 5-fold split needs them)")
    args = ap.parse_args()

    emb = np.load(args.embeddings)["emb"]
    proteins = pd.read_csv(args.proteins)
    labels_df = pd.read_csv(args.labels)
    labels_df["sequence"] = labels_df.sequence.astype(str).str.strip().str.upper()
    merged = proteins.merge(labels_df[["sequence", "group"]].drop_duplicates("sequence"),
                            on="sequence", how="left")
    keep = merged.group.notna() & (merged.group.astype(str).str.lower() != "unassigned")
    counts = merged.loc[keep, "group"].value_counts()
    keep &= merged.group.isin(counts[counts >= args.min_class].index)
    idx = np.where(keep.to_numpy())[0]
    labels = merged.group.to_numpy()[idx].astype(str)
    print(f"[1/4] {len(idx)} labelled proteins, {len(np.unique(labels))} groups: "
          + ", ".join(f"{g} {n}" for g, n in pd.Series(labels).value_counts().items()))

    print(f"[2/4] homology-aware split at {args.identity:.0%} identity")
    seqs = merged.sequence.iloc[idx]
    groups = mmseqs_clusters(seqs, args.outdir / "mmseqs_cluster", args.identity, args.coverage)
    split_kind = "mmseqs2"
    if groups is None:
        groups = kmer_clusters(seqs)
        split_kind = "3-mer fallback"

    results: dict = {"split": split_kind, "identity": args.identity, "n": int(len(idx))}
    for view, slice_ in (("1536-d", slice(None)), ("segment A", slice(0, emb.shape[1] // 2))):
        print(f"\n[3/4] models — {view}  (balanced accuracy, {args.repeats}x5-fold, homologs held out)")
        scores = run_models(emb[idx, slice_], labels, groups,
                            merged.length_aa.to_numpy()[idx], args.repeats, args.seed)
        summary = scores.groupby("model").balanced_accuracy.agg(["mean", "std"]).sort_values("mean")
        for name, row in summary.iterrows():
            print(f"    {name:<24} {row['mean']:.3f}  ±{row['std']:.3f}")
        scores.to_csv(args.outdir / f"classifier_scores_{view.replace(' ', '_')}.csv", index=False)
        results[f"models_{view}"] = summary.reset_index().to_dict(orient="records")

    print("\n[4/4] where it fails, and sequence vs embeddings")
    report, oof = per_class_recall(emb[idx], labels, groups, args.seed)
    report.to_csv(args.outdir / "per_class_recall.csv")
    pd.DataFrame({"protein_idx": merged.protein_idx.to_numpy()[idx],
                  "true": labels, "predicted": oof,
                  "cluster": groups}).to_csv(args.outdir / "oof_predictions.csv", index=False)
    for cls in sorted(set(labels)):
        if cls in report.index:
            r = report.loc[cls]
            print(f"    {cls:<24} recall {r['recall']:.2f}  precision {r['precision']:.2f}  "
                  f"n={int(r['support'])}")
    results["per_class"] = report.reset_index().to_dict(orient="records")

    hom = homolog_split_analysis(emb[idx], labels, seqs,
                                 args.outdir / "mmseqs_homolog", args.identity, args.seed)
    if hom:
        results["homolog_analysis"] = hom

    (args.outdir / "classification_results.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"\n  wrote {args.outdir / 'classification_results.json'}")


if __name__ == "__main__":
    main()
