#!/usr/bin/env python
"""
Hypothesis 1 — Is the protein map meaningful, and what does it encode?

Pipeline
  1. Collect the unique protein sequences of a dataset.
  2. Embed them with the CheMLT-F protein encoder (encoder2 of the released
     multitask checkpoint), exactly as the model is used during training:
     the sequence is tokenised, cut into two 512-token segments, each segment
     is passed through the same DeBERTa encoder, and the two [CLS] vectors are
     concatenated -> 1536-d protein embedding.
  3. Build the full N x N cosine-similarity and Euclidean-distance matrices.
  4. Ask what the map encodes:
       a. (optional) label agreement among k nearest neighbours, against a
          label-shuffle chance baseline  -- needs --labels
       b. agreement with sequence similarity (MMseqs2 baseline) -- needs the
          `mmseqs` binary on PATH; skipped silently otherwise
       c. length / second-segment artefact control (slide 15 of week 11):
          proteins longer than one 512-token segment are flagged, because they
          are embedded with a real second segment while short proteins get an
          all-padding one.

Model
  CheMLT-F, Mun & Fazli, J Cheminform 18:69 (2026)
  paper   https://doi.org/10.1186/s13321-026-01199-1
  code    https://github.com/vmun/CheMLT-F
  weights https://huggingface.co/BoulderyBoulder/CheMLT-F   (GitHub copies are LFS stubs)

Hardware
  96M-parameter model, 6 DeBERTa layers, hidden 768, 512 tokens per segment.
  Inference only. Runs on a MacBook Air (M-series, CPU or MPS) in minutes;
  no CUDA anywhere in this file.

Usage
  python hypothesis1_protein_map.py                     # BindingDB pairs.csv, default
  python hypothesis1_protein_map.py --labels fams.csv   # with class labels
  python hypothesis1_protein_map.py --device cpu --max-proteins 100   # quick smoke test
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HF_REPO = "BoulderyBoulder/CheMLT-F"
CKPT_SUBDIR = "Models/Stratified_CheMLT-F"      # fine-tuned multitask checkpoint
PROTO_SUBDIR = "Pre-Training/ProteinModelDeb"   # protein tokenizer + base config
SEG_LEN = 512                                   # tokens per segment (2 segments = 1024)


# --------------------------------------------------------------------------
# 1. input
# --------------------------------------------------------------------------
def load_proteins(csv_path: Path, seq_col: str, max_proteins: int | None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if seq_col not in df.columns:
        raise SystemExit(f"column '{seq_col}' not in {csv_path} (have: {list(df.columns)})")
    seqs = (
        df[seq_col].dropna().astype(str).str.strip().str.upper().drop_duplicates().sort_values()
    )
    out = pd.DataFrame({"sequence": seqs.values})
    out["length_aa"] = out.sequence.str.len()
    if max_proteins:
        out = out.head(max_proteins).copy()
    out.insert(0, "protein_idx", range(len(out)))
    return out


# --------------------------------------------------------------------------
# 2. CheMLT-F protein encoder
# --------------------------------------------------------------------------
def pick_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_protein_encoder(cache_dir: Path, device: str):
    """Return (encoder, tokenizer). encoder2 weights come from the multitask checkpoint."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, DebertaTokenizerFast, DebertaV2Model

    local = Path(
        snapshot_download(
            repo_id=HF_REPO,
            cache_dir=str(cache_dir),
            allow_patterns=[f"{CKPT_SUBDIR}/*", f"{PROTO_SUBDIR}/*"],
        )
    )
    tok = DebertaTokenizerFast.from_pretrained(local / PROTO_SUBDIR)
    config = AutoConfig.from_pretrained(local / PROTO_SUBDIR)   # vocab 3262, 6 layers, h=768

    encoder = DebertaV2Model(config)
    state = load_file(local / CKPT_SUBDIR / "model.safetensors")
    enc2 = {k[len("encoder2.") :]: v for k, v in state.items() if k.startswith("encoder2.")}
    if not enc2:
        raise SystemExit(
            "no 'encoder2.*' tensors in the checkpoint -- the released layout changed; "
            f"keys look like: {list(state)[:5]}"
        )
    missing, unexpected = encoder.load_state_dict(enc2, strict=False)
    print(f"  protein encoder: {len(enc2)} tensors loaded "
          f"({len(missing)} missing, {len(unexpected)} unexpected)")
    if missing:
        print(f"  missing (first 5): {missing[:5]}")
    encoder.eval().to(device)
    for p in encoder.parameters():
        p.requires_grad_(False)
    n_par = sum(p.numel() for p in encoder.parameters())
    print(f"  parameters: {n_par/1e6:.1f}M, device: {device}")
    return encoder, tok


def two_segments(tok, sequence: str):
    """CheMLT-F protein input: tokens[:512] and tokens[512:1024], padded. See MMAT-Prepare.ipynb."""
    ids = tok(sequence)["input_ids"]
    pad = tok.pad_token_id
    a, b = ids[:SEG_LEN], ids[SEG_LEN : 2 * SEG_LEN]
    la, lb = len(a), len(b)
    a = a + [pad] * (SEG_LEN - la)
    b = b + [pad] * (SEG_LEN - lb)
    mask_a = [1] * la + [0] * (SEG_LEN - la)
    mask_b = [1] * lb + [0] * (SEG_LEN - lb)
    return a, mask_a, b, mask_b, len(ids)


def embed_proteins(proteins: pd.DataFrame, encoder, tok, device: str, batch_size: int):
    import torch

    n = len(proteins)
    emb = np.zeros((n, 2 * encoder.config.hidden_size), dtype=np.float32)
    n_tokens, used_second, truncated = [], [], []

    t0 = time.time()
    for start in range(0, n, batch_size):
        chunk = proteins.sequence.iloc[start : start + batch_size].tolist()
        packed = [two_segments(tok, s) for s in chunk]
        a = torch.tensor([p[0] for p in packed], device=device)
        ma = torch.tensor([p[1] for p in packed], device=device)
        b = torch.tensor([p[2] for p in packed], device=device)
        mb = torch.tensor([p[3] for p in packed], device=device)
        for p in packed:
            n_tokens.append(p[4])
            used_second.append(p[4] > SEG_LEN)
            truncated.append(p[4] > 2 * SEG_LEN)

        with torch.no_grad():
            cls_a = encoder(input_ids=a, attention_mask=ma).last_hidden_state[:, 0, :]
            cls_b = encoder(input_ids=b, attention_mask=mb).last_hidden_state[:, 0, :]
        emb[start : start + len(chunk)] = (
            torch.cat([cls_a, cls_b], dim=1).float().cpu().numpy()
        )
        done = min(start + batch_size, n)
        rate = done / (time.time() - t0)
        print(f"\r  embedded {done}/{n}  ({rate:.1f} proteins/s)", end="", flush=True)
    print()

    proteins = proteins.copy()
    proteins["n_tokens"] = n_tokens
    proteins["uses_second_segment"] = used_second
    proteins["truncated_over_1024"] = truncated
    return emb, proteins


# --------------------------------------------------------------------------
# 3. the map
# --------------------------------------------------------------------------
def similarity_matrices(emb: np.ndarray):
    x = emb.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        norm = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
        cos = norm @ norm.T
        sq = (x * x).sum(1)
        d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0.0)
    return np.clip(cos, -1, 1).astype(np.float32), np.sqrt(d2).astype(np.float32)


def padding_segment_report(emb: np.ndarray, proteins: pd.DataFrame) -> dict:
    """The second 768 dims are a CONSTANT for every protein short enough to fit one segment.

    CheMLT-F pads the second segment entirely, so its [CLS] carries no information about
    the protein -- it is the same vector for all of them. That constant block is shared by
    ~87% of proteins and inflates every pairwise cosine among them. Hypothesis 1 therefore
    has to be read on segment A as well, not only on the 1536-d concatenation.
    """
    short = ~proteins.uses_second_segment.to_numpy()
    seg_b = emb[:, emb.shape[1] // 2 :]
    rep = {
        "n_short_one_segment": int(short.sum()),
        "n_long_two_segments": int((~short).sum()),
    }
    if short.sum() > 1:
        rep["segment_b_sd_across_short_proteins"] = float(seg_b[short].std(axis=0).mean())
    return rep


def knn_indices(cos: np.ndarray, k: int) -> np.ndarray:
    c = cos.copy()
    np.fill_diagonal(c, -np.inf)
    return np.argpartition(-c, kth=k - 1, axis=1)[:, :k]


def label_agreement(cos: np.ndarray, labels: np.ndarray, k: int, n_shuffles: int, seed: int):
    nn = knn_indices(cos, k)
    agree = (labels[nn] == labels[:, None]).mean()
    rng = np.random.default_rng(seed)
    chance = [
        (rng.permutation(labels)[nn] == rng.permutation(labels)[:, None]).mean()
        for _ in range(n_shuffles)
    ]
    return float(agree), float(np.mean(chance)), float(np.percentile(chance, 95))


def separation_scores(cos: np.ndarray, labels: np.ndarray, k: int, n_shuffles: int, seed: int):
    """k-NN agreement plus the two baselines a group/subgroup claim has to beat."""
    agree, chance, chance_p95 = label_agreement(cos, labels, k, n_shuffles, seed)
    _, counts = np.unique(labels, return_counts=True)
    majority = float(counts.max() / counts.sum())
    nn = knn_indices(cos, k)
    within = float(np.take_along_axis(cos, nn, axis=1).mean())
    return {
        "n": int(len(labels)),
        "n_classes": int(len(counts)),
        "knn_agreement": agree,
        "majority_baseline": majority,
        "shuffle_chance": chance,
        "shuffle_p95": chance_p95,
        "mean_knn_cosine": within,
    }


def hierarchy_report(cos: np.ndarray, cos_a: np.ndarray, merged: pd.DataFrame, k: int,
                     n_shuffles: int, seed: int, min_group: int, min_subgroup: int):
    """Hypothesis 1 at two levels: the groups, then the subgroups inside each group.

    Flat 7-way agreement hides both failure modes we know about: a leftover bin like
    'enzyme' drags the global number down, and a group that is 87% one subclass can look
    separated when it is only unbalanced. So every row carries its own majority baseline
    and its own label-shuffle chance, and the subgroup rows are computed **inside** the
    group (the submatrix), which is the question Hypothesis 2 actually needs answered.
    """
    rows = []
    g = merged["group"].to_numpy()
    ok = pd.notna(merged["group"]).to_numpy()
    idx = np.where(ok)[0]

    print(f"\n  level 1 — groups ({merged.loc[ok, 'group'].nunique()} of them, {ok.sum()} proteins)")
    for name, matrix in (("1536-d", cos), ("segment A", cos_a)):
        s = separation_scores(matrix[np.ix_(idx, idx)], g[idx], k, n_shuffles, seed)
        rows.append({"level": "group", "group": "ALL", "embedding": name, **s})
        print(f"    {name:<10} {k}-NN agreement {s['knn_agreement']:.3f}   "
              f"majority {s['majority_baseline']:.3f}   "
              f"chance {s['shuffle_chance']:.3f} (p95 {s['shuffle_p95']:.3f})")

    if "subgroup" not in merged.columns or merged["subgroup"].notna().sum() == 0:
        print("  level 2 — no subgroup column: skipping (kinase groups, GPCR classes, NR1-3)")
        return pd.DataFrame(rows)

    print(f"\n  level 2 — subgroups inside each group")
    for group_name, part in merged[ok].groupby("group"):
        sub_ok = part["subgroup"].notna()
        part = part[sub_ok]
        if len(part) < min_group or part["subgroup"].nunique() < 2:
            continue
        keep = part.groupby("subgroup")["subgroup"].transform("size") >= min_subgroup
        part = part[keep]
        if len(part) < min_group or part["subgroup"].nunique() < 2:
            continue
        sub_idx = part.index.to_numpy()
        labels = part["subgroup"].to_numpy()
        line = f"    {str(group_name)[:26]:<26} n={len(part):<4} {part['subgroup'].nunique()} subgroups:"
        for name, matrix in (("1536-d", cos), ("segment A", cos_a)):
            s = separation_scores(matrix[np.ix_(sub_idx, sub_idx)], labels, k, n_shuffles, seed)
            rows.append({"level": "subgroup", "group": group_name, "embedding": name, **s})
            line += (f"  [{name}] {s['knn_agreement']:.3f}"
                     f" (majority {s['majority_baseline']:.2f}, chance {s['shuffle_chance']:.2f})")
        print(line)
    return pd.DataFrame(rows)


def label_type_table(cos: np.ndarray, dist: np.ndarray, merged: pd.DataFrame,
                     columns: list, ks: list, n_shuffles: int, seed: int) -> pd.DataFrame:
    """Slide 9/11: neighbour agreement per label type, cosine vs Euclidean, several k.

    Euclidean is included because the outline asks for it: with a constant block in half
    the dimensions the two metrics are not interchangeable -- cosine is invariant to the
    norm, Euclidean is not, so a disagreement between them is itself informative.
    """
    rows = []
    for col in columns:
        if col not in merged.columns:
            continue
        have = merged[col].notna().to_numpy()
        if have.sum() < 20:
            print(f"    {col:<18} only {have.sum()} labelled, skipped")
            continue
        idx = np.where(have)[0]
        labels = merged[col].to_numpy()[idx]
        sub_cos = cos[np.ix_(idx, idx)]
        sub_neg = -dist[np.ix_(idx, idx)]  # nearest in Euclidean = largest -distance
        for k in ks:
            a_cos, chance, p95 = label_agreement(sub_cos, labels, k, n_shuffles, seed)
            a_euc, _, _ = label_agreement(sub_neg, labels, k, 1, seed)
            rows.append({"label_type": col, "n": int(have.sum()),
                         "n_classes": int(pd.unique(labels).size), "k": k,
                         "agreement_cosine": a_cos, "agreement_euclidean": a_euc,
                         "chance": chance, "chance_p95": p95})
        last = rows[-1]
        print(f"    {col:<18} n={last['n']:<4} classes={last['n_classes']:<4} "
              f"k={last['k']}: cosine {last['agreement_cosine']:.3f}  "
              f"euclidean {last['agreement_euclidean']:.3f}  chance {last['chance']:.3f}")
    return pd.DataFrame(rows)


def tightness_table(cos: np.ndarray, merged: pd.DataFrame, group_col: str = "group") -> pd.DataFrame:
    """Slide 14: how tight is each group in embedding space, regardless of labels elsewhere."""
    rows = []
    for name, part in merged[merged[group_col].notna()].groupby(group_col):
        idx = part.index.to_numpy()
        if len(idx) < 3:
            continue
        block = cos[np.ix_(idx, idx)]
        iu = np.triu_indices(len(idx), k=1)
        others = np.setdiff1d(np.arange(cos.shape[0]), idx)
        rows.append({
            "group": name, "n": len(idx),
            "mean_within_cosine": float(block[iu].mean()),
            "mean_to_rest_cosine": float(cos[np.ix_(idx, others)].mean()) if len(others) else float("nan"),
        })
    t = pd.DataFrame(rows)
    if len(t):
        t["separation"] = t.mean_within_cosine - t.mean_to_rest_cosine
        t = t.sort_values("separation", ascending=False)
        print("\n  group tightness (slide 14)")
        for r in t.itertuples():
            print(f"    {str(r.group)[:24]:<24} n={r.n:<4} within {r.mean_within_cosine:.3f}  "
                  f"to rest {r.mean_to_rest_cosine:.3f}  separation {r.separation:+.3f}")
    return t


def hierarchy_order(merged: pd.DataFrame, cos: np.ndarray):
    """Order proteins group -> subgroup -> embedding cluster, and return the group boundaries."""
    have = merged["group"].notna().to_numpy()
    idx = np.where(have)[0]
    sub = merged.iloc[idx].copy()
    sub["_row"] = idx
    key_cols = ["group"] + (["subgroup"] if "subgroup" in sub.columns else [])
    sub = sub.sort_values(key_cols, kind="stable", na_position="last")
    order = sub["_row"].to_numpy()
    boundaries, names = [], []
    groups = sub["group"].to_numpy()
    start = 0
    for i in range(1, len(groups) + 1):
        if i == len(groups) or groups[i] != groups[start]:
            boundaries.append(i)
            names.append((str(groups[start]), (start + i) / 2))
            start = i
    return order, boundaries[:-1], names


# --------------------------------------------------------------------------
# 4. MMseqs2 sequence-similarity baseline (optional)
# --------------------------------------------------------------------------
def mmseqs_identity_matrix(proteins: pd.DataFrame, workdir: Path, sensitivity: float = 7.5,
                           evalue: float = 1e-3, min_coverage: float = 0.5):
    """All-vs-all sequence identity, coverage-filtered. None when mmseqs is not installed.

    A raw `fident` is the identity *within the local alignment*, so a 20-residue hit between
    two unrelated proteins can read 0.4. Without a coverage filter nearly every protein ends
    up with a 'homolog' and the comparison against the embeddings becomes meaningless, so a
    hit only counts when the alignment spans at least `min_coverage` of the shorter sequence.
    """
    exe = shutil.which("mmseqs")
    if exe is None:
        print("  mmseqs not on PATH -- skipping the sequence baseline "
              "(install with: brew install mmseqs2)")
        return None

    # the cache is only valid for the exact protein set it was built from: row indices in
    # hits.tsv are positions in that set, so reusing it for a different subset silently
    # mislabels pairs (or indexes past the end)
    import hashlib

    signature = hashlib.sha256(
        ("\n".join(proteins.sequence.astype(str))).encode()
    ).hexdigest()[:16]
    tsv = workdir / "hits.tsv"
    sig_file = workdir / "signature.txt"
    if tsv.exists() and sig_file.exists() and sig_file.read_text().strip() == signature:
        print(f"  reusing {tsv}")
        return _identity_from_hits(tsv, len(proteins), min_coverage)

    # mmseqs refuses to overwrite an existing database, so start from a clean directory
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True, exist_ok=True)
    fasta = workdir / "proteins.fasta"
    with fasta.open("w") as fh:
        for i, s in zip(proteins.protein_idx, proteins.sequence):
            fh.write(f">{i}\n{s}\n")

    db, res, tmp = (workdir / x for x in ("db", "res", "tmp"))
    cmds = [
        [exe, "createdb", str(fasta), str(db)],
        [exe, "search", str(db), str(db), str(res), str(tmp),
         "-s", str(sensitivity), "--max-seqs", "2000", "-e", str(evalue)],
        [exe, "convertalis", str(db), str(db), str(res), str(tsv),
         "--format-output", "query,target,fident,alnlen,qlen,tlen"],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-800:]
            print(f"  mmseqs failed: {cmd[1]}\n{tail}")
            return None
    sig_file.write_text(signature)
    return _identity_from_hits(tsv, len(proteins), min_coverage)


def _identity_from_hits(tsv: Path, n: int, min_coverage: float) -> np.ndarray:
    ident = np.zeros((n, n), dtype=np.float32)
    hits = pd.read_csv(tsv, sep="\t", header=None,
                       names=["q", "t", "fident", "alnlen", "qlen", "tlen"])
    before = len(hits)
    cov = hits.alnlen / hits[["qlen", "tlen"]].min(axis=1)
    hits = hits[cov >= min_coverage]
    q = hits.q.to_numpy(int)
    t = hits.t.to_numpy(int)
    f = hits.fident.to_numpy(np.float32)
    ident[q, t] = np.maximum(ident[q, t], f)
    ident[t, q] = np.maximum(ident[t, q], f)
    np.fill_diagonal(ident, 1.0)
    off = ~np.eye(n, dtype=bool)
    print(f"  mmseqs: {before} alignments, {len(hits)} kept at coverage >= {min_coverage:.0%}; "
          f"{(ident[off] > 0).mean():.2%} of the off-diagonal matrix non-zero")
    return ident


def compare_with_sequence(cos: np.ndarray, ident: np.ndarray, k: int):
    """Does the embedding map reproduce sequence similarity, and where does it differ?"""
    from scipy.stats import spearmanr

    n = cos.shape[0]
    iu = np.triu_indices(n, k=1)
    rho_all = spearmanr(cos[iu], ident[iu]).statistic
    # pairs with no alignment are censored at 0, not measured as 'identity 0', so the
    # correlation that means something is the one over pairs MMseqs2 could align at all
    aligned = ident[iu] > 0
    rho_aligned = (spearmanr(cos[iu][aligned], ident[iu][aligned]).statistic
                   if aligned.sum() > 10 else float("nan"))

    nn_emb = knn_indices(cos, 1)[:, 0]
    i_no_diag = ident.copy()
    np.fill_diagonal(i_no_diag, -1)
    nn_seq = i_no_diag.argmax(1)
    best_ident = i_no_diag.max(1)

    has_homolog = best_ident >= 0.30
    top1_match = float((nn_emb == nn_seq)[has_homolog].mean()) if has_homolog.any() else float("nan")
    # for proteins with no sequence homolog, is the embedding neighbour anything at all?
    nn_cos = cos[np.arange(n), nn_emb]
    return {
        "spearman_cosine_vs_identity_all_pairs": float(rho_all),
        "spearman_cosine_vs_identity_aligned_pairs": float(rho_aligned),
        "fraction_of_pairs_alignable": float(aligned.mean()),
        "proteins_with_homolog_ident>=0.30": int(has_homolog.sum()),
        "top1_neighbour_agreement_on_those": top1_match,
        "mean_top1_cosine_no_homolog_group": float(nn_cos[~has_homolog].mean())
        if (~has_homolog).any()
        else float("nan"),
        "mean_top1_cosine_homolog_group": float(nn_cos[has_homolog].mean())
        if has_homolog.any()
        else float("nan"),
    }


# --------------------------------------------------------------------------
# 5. figures
# --------------------------------------------------------------------------
def cluster_order(cos: np.ndarray) -> np.ndarray:
    """Average-linkage leaf order, so block structure in the map is visible."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    d = np.clip(1.0 - cos, 0.0, None).astype(np.float64)
    np.fill_diagonal(d, 0.0)
    d = (d + d.T) / 2
    return np.asarray(leaves_list(linkage(squareform(d, checks=False), method="average")))


def plot_matrix(cos: np.ndarray, order: np.ndarray, out: Path, title: str,
                boundaries=None, group_names=None, axis_label: str = "protein"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = cos[np.ix_(order, order)]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(m, cmap="magma", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(title)
    if boundaries:
        for b in boundaries:
            ax.axhline(b - 0.5, color="#5CE1E6", lw=0.7)
            ax.axvline(b - 0.5, color="#5CE1E6", lw=0.7)
    if group_names:
        ax.set_xticks([pos for _, pos in group_names])
        ax.set_xticklabels([n for n, _ in group_names], rotation=45, ha="right", fontsize=7)
        ax.set_yticks([pos for _, pos in group_names])
        ax.set_yticklabels([n for n, _ in group_names], fontsize=7)
    else:
        ax.set_xlabel(axis_label)
        ax.set_ylabel(axis_label)
    fig.colorbar(im, ax=ax, label="cosine similarity")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"  wrote {out}")


def plot_length_effect(proteins: pd.DataFrame, cos: np.ndarray, out: Path, k: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nn = knn_indices(cos, k)
    mean_nn_cos = np.take_along_axis(cos, nn, axis=1).mean(1)
    second = proteins.uses_second_segment.to_numpy()
    fig, ax = plt.subplots(figsize=(6, 4))
    for flag, name, colour in [(False, "one segment (<=512 tokens)", "#4C72B0"),
                               (True, "two segments (>512 tokens)", "#C44E52")]:
        ax.scatter(proteins.length_aa[second == flag], mean_nn_cos[second == flag],
                   s=10, alpha=0.6, label=name, color=colour)
    ax.set_xscale("log")
    ax.set_xlabel("protein length (aa, log scale)")
    ax.set_ylabel(f"mean cosine to {k} nearest neighbours")
    ax.set_title("Length / second-segment artefact control")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"  wrote {out}")


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path,
                    default=HERE / "BindingDB_5000_matched_pairs" / "pairs.csv")
    ap.add_argument("--seq-col", default="protein_sequence")
    ap.add_argument("--labels", type=Path, default=None,
                    help="CSV with columns sequence,group[,subgroup]: the 7 superfamilies and, "
                         "inside them, kinase groups / GPCR classes / NR1-3")
    ap.add_argument("--group-col", default="group")
    ap.add_argument("--subgroup-col", default="subgroup")
    ap.add_argument("--min-group", type=int, default=20,
                    help="skip the subgroup test for groups smaller than this")
    ap.add_argument("--min-subgroup", type=int, default=5,
                    help="drop subgroups with fewer members than this")
    ap.add_argument("--extra-label-cols", default="uniprot_family,pfam1,ec3",
                    help="other label types to score, as on slides 9 and 11")
    ap.add_argument("--ks", default="1,5,10", help="neighbourhood sizes to report")
    ap.add_argument("--drop-unassigned", action="store_true",
                    help="treat group 'unassigned' as unlabelled instead of a class")
    ap.add_argument("--outdir", type=Path, default=HERE / "hypothesis1_out")
    ap.add_argument("--cache-dir", type=Path, default=HERE / ".model_cache")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-proteins", type=int, default=None)
    ap.add_argument("-k", "--k-neighbours", type=int, default=5)
    ap.add_argument("--n-shuffles", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-mmseqs", action="store_true")
    ap.add_argument("--recompute", action="store_true", help="ignore cached embeddings")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    print(f"[1/5] proteins from {args.input}")
    proteins = load_proteins(args.input, args.seq_col, args.max_proteins)
    print(f"  {len(proteins)} unique sequences, "
          f"median length {int(proteins.length_aa.median())} aa, "
          f"longest {int(proteins.length_aa.max())} aa")

    cache = args.outdir / "embeddings.npz"
    if cache.exists() and not args.recompute:
        print(f"[2/5] cached embeddings from {cache}")
        z = np.load(cache, allow_pickle=True)
        emb = z["emb"]
        proteins = pd.read_csv(args.outdir / "proteins.csv")
        if len(proteins) != emb.shape[0]:
            raise SystemExit("cache does not match the input -- rerun with --recompute")
    else:
        print("[2/5] CheMLT-F protein encoder")
        device = pick_device(args.device)
        encoder, tok = load_protein_encoder(args.cache_dir, device)
        emb, proteins = embed_proteins(proteins, encoder, tok, device, args.batch_size)
        np.savez_compressed(cache, emb=emb)
        proteins.to_csv(args.outdir / "proteins.csv", index=False)
        print(f"  wrote {cache} and {args.outdir / 'proteins.csv'}")
    print(f"  embedding matrix: {emb.shape} "
          f"({int(proteins.uses_second_segment.sum())} proteins use the second segment, "
          f"{int(proteins.truncated_over_1024.sum())} truncated past 1024 tokens)")

    print("[3/5] cosine / Euclidean matrices")
    cos, dist = similarity_matrices(emb)
    cos_a, dist_a = similarity_matrices(emb[:, : emb.shape[1] // 2])  # segment A only
    np.savez_compressed(args.outdir / "matrices.npz", cosine=cos, euclidean=dist,
                        cosine_segment_a=cos_a, euclidean_segment_a=dist_a)
    iu = np.triu_indices(len(cos), k=1)
    print(f"  cosine (1536-d) off-diagonal: mean {cos[iu].mean():.3f}, sd {cos[iu].std():.3f}, "
          f"min {cos[iu].min():.3f}, max {cos[iu].max():.3f}")
    print(f"  cosine (segment A, 768-d):    mean {cos_a[iu].mean():.3f}, sd {cos_a[iu].std():.3f}, "
          f"min {cos_a[iu].min():.3f}, max {cos_a[iu].max():.3f}")
    print(f"  euclidean off-diagonal: mean {dist[iu].mean():.2f}, sd {dist[iu].std():.2f}")
    pad = padding_segment_report(emb, proteins)
    print(f"  second segment: {pad['n_long_two_segments']} proteins use a real one; for the "
          f"other {pad['n_short_one_segment']} it is all padding "
          f"(sd across them {pad.get('segment_b_sd_across_short_proteins', float('nan')):.2e} "
          f"-> a constant block in half the dimensions)")

    results: dict = {
        "input": str(args.input),
        "n_proteins": int(len(proteins)),
        "embedding_dim": int(emb.shape[1]),
        "k": args.k_neighbours,
        "cosine_offdiag_mean": float(cos[iu].mean()),
        "cosine_offdiag_sd": float(cos[iu].std()),
        "cosine_segment_a_offdiag_mean": float(cos_a[iu].mean()),
        "cosine_segment_a_offdiag_sd": float(cos_a[iu].std()),
        "proteins_using_second_segment": int(proteins.uses_second_segment.sum()),
        **pad,
    }

    print("[4/5] what does the map encode?")
    order = cluster_order(cos)  # replaced by the group/subgroup order when labels exist
    boundaries = group_names = None
    if args.labels and args.labels.exists():
        lab_df = pd.read_csv(args.labels)
        lab_df["sequence"] = lab_df.sequence.astype(str).str.strip().str.upper()
        cols = {args.group_col: "group"}
        if args.subgroup_col and args.subgroup_col in lab_df.columns:
            cols[args.subgroup_col] = "subgroup"
        lab_df = lab_df.rename(columns=cols)
        extra = [c for c in args.extra_label_cols.split(",") if c and c in lab_df.columns]
        keep = ["sequence", "group"] + (["subgroup"] if "subgroup" in lab_df.columns else []) + extra
        merged = proteins.merge(lab_df[keep].drop_duplicates("sequence"), on="sequence", how="left")
        if args.drop_unassigned:
            merged.loc[merged.group.astype(str).str.lower() == "unassigned", ["group", "subgroup"]] = np.nan
        n_lab = int(merged.group.notna().sum())
        print(f"  labels for {n_lab}/{len(merged)} proteins"
              + (f", subgroups for {int(merged.subgroup.notna().sum())}"
                 if "subgroup" in merged.columns else ""))
        if n_lab > args.k_neighbours:
            table = hierarchy_report(cos, cos_a, merged, args.k_neighbours, args.n_shuffles,
                                     args.seed, args.min_group, args.min_subgroup)
            table.to_csv(args.outdir / "separation_by_group.csv", index=False)
            print(f"\n  wrote {args.outdir / 'separation_by_group.csv'}")
            results["separation"] = table.to_dict(orient="records")
            results["n_labelled"] = n_lab

            ks = [int(x) for x in str(args.ks).split(",")]
            print(f"\n  label types — neighbour agreement, cosine vs Euclidean (slides 9 & 11)")
            by_type = label_type_table(cos, dist, merged, ["group", "subgroup"] + extra,
                                       ks, args.n_shuffles, args.seed)
            by_type.to_csv(args.outdir / "agreement_by_label_type.csv", index=False)
            results["by_label_type"] = by_type.to_dict(orient="records")

            tight = tightness_table(cos, merged)
            tight.to_csv(args.outdir / "group_tightness.csv", index=False)
            results["tightness"] = tight.to_dict(orient="records")

            order, boundaries, group_names = hierarchy_order(merged, cos)
        merged.to_csv(args.outdir / "proteins_labelled.csv", index=False)
    else:
        print("  no --labels given: skipping the group / subgroup tests\n"
              "  (expected a CSV with columns: sequence,group[,subgroup] — e.g. the 7 "
              "superfamilies plus kinase groups / GPCR classes / NR1-3)")

    if not args.skip_mmseqs:
        ident = mmseqs_identity_matrix(proteins, args.outdir / "mmseqs")
        if ident is not None:
            np.savez_compressed(args.outdir / "sequence_identity.npz", identity=ident)
            seq_stats = compare_with_sequence(cos, ident, args.k_neighbours)
            for key, val in seq_stats.items():
                print(f"  {key}: {val:.4f}" if isinstance(val, float) else f"  {key}: {val}")
            results |= seq_stats

    print("[5/5] figures and summary")
    plot_matrix(cos, order, args.outdir / "cosine_matrix.png",
                f"CheMLT-F protein map — {len(order)} proteins, cosine (1536-d)",
                boundaries, group_names)
    plot_matrix(cos_a, order if boundaries else cluster_order(cos_a),
                args.outdir / "cosine_matrix_segment_a.png",
                "Same proteins and order, segment A only (768-d)",
                boundaries, group_names)
    plot_length_effect(proteins, cos, args.outdir / "length_control.png", args.k_neighbours)
    (args.outdir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"  wrote {args.outdir / 'results.json'}")
    print("\ndone.")


if __name__ == "__main__":
    main()
