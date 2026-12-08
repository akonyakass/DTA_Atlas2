#!/usr/bin/env python
"""
Hypothesis 1, molecular side: what does the ligand map encode?

The protein analysis has a sequence baseline (MMseqs2 identity) and family labels. This is
the same experiment with the molecular equivalents:

  encoder      CheMLT-F's SMILES encoder -- encoder1 of the released checkpoint, the [CLS]
               of a single 512-token segment, 768-d (the molecule side is not split in two)
  baseline     Tanimoto similarity over several fingerprints: ECFP4, ECFP6, FCFP4, RDKit,
               MACCS, atom pairs. "Compare different fingerprints" from the outline -- they
               disagree with each other, so which one the encoder resembles is the question.
  labels       Bemis-Murcko scaffolds (the molecule's ring system = its family) and the
               generic scaffold (same skeleton with atom types erased)

Questions it answers
  1. Does the encoder's cosine mean the same thing as Tanimoto, and for which fingerprint?
  2. Do molecules with the same scaffold land near each other, above chance?
  3. Is Tanimoto a better scaffold predictor than the encoder, as sequence search was better
     than the protein embedding where a homolog existed?

Usage
  python molecular_map.py                       # all unique ligands in pairs.csv
  python molecular_map.py --max-molecules 500   # quick pass
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hypothesis1_protein_map import (HF_REPO, CKPT_SUBDIR, knn_indices, label_agreement,
                                     pick_device, plot_matrix, separation_scores,
                                     similarity_matrices)

HERE = Path(__file__).resolve().parent
SMILES_SUBDIR = "Pre-Training/PubchemModelDeberta"
MAX_TOKENS = 512


# --------------------------------------------------------------------------
# the molecule encoder
# --------------------------------------------------------------------------
def load_molecule_encoder(cache_dir: Path, device: str):
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, DebertaTokenizerFast, DebertaV2Model

    local = Path(snapshot_download(repo_id=HF_REPO, cache_dir=str(cache_dir),
                                   allow_patterns=[f"{CKPT_SUBDIR}/*", f"{SMILES_SUBDIR}/*"]))
    tok = DebertaTokenizerFast.from_pretrained(local / SMILES_SUBDIR)
    config = AutoConfig.from_pretrained(local / SMILES_SUBDIR)
    encoder = DebertaV2Model(config)
    state = load_file(local / CKPT_SUBDIR / "model.safetensors")
    enc1 = {k[len("encoder1.") :]: v for k, v in state.items() if k.startswith("encoder1.")}
    if not enc1:
        raise SystemExit("no 'encoder1.*' tensors in the checkpoint")
    missing, unexpected = encoder.load_state_dict(enc1, strict=False)
    print(f"  molecule encoder: {len(enc1)} tensors "
          f"({len(missing)} missing, {len(unexpected)} unexpected), device {device}")
    encoder.eval().to(device)
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder, tok


def embed_molecules(smiles: list, encoder, tok, device: str, batch_size: int) -> np.ndarray:
    """[CLS] per molecule. Padding is per batch, which the attention mask makes equivalent
    to the fixed 512 padding used in training -- verified in verify_padding()."""
    import torch

    out = np.zeros((len(smiles), encoder.config.hidden_size), dtype=np.float32)
    t0 = time.time()
    for start in range(0, len(smiles), batch_size):
        chunk = smiles[start : start + batch_size]
        enc = tok(chunk, padding=True, truncation=True, max_length=MAX_TOKENS,
                  return_tensors="pt").to(device)
        with torch.no_grad():
            cls = encoder(**enc).last_hidden_state[:, 0, :]
        out[start : start + len(chunk)] = cls.float().cpu().numpy()
        done = min(start + batch_size, len(smiles))
        print(f"\r  embedded {done}/{len(smiles)}  ({done/(time.time()-t0):.0f}/s)",
              end="", flush=True)
    print()
    return out


def verify_padding(smiles: list, encoder, tok, device: str) -> float:
    """Dynamic padding must give the same [CLS] as padding to 512; report the worst gap."""
    import torch

    sample = smiles[:8]
    with torch.no_grad():
        dyn = tok(sample, padding=True, truncation=True, max_length=MAX_TOKENS,
                  return_tensors="pt").to(device)
        fixed = tok(sample, padding="max_length", truncation=True, max_length=MAX_TOKENS,
                    return_tensors="pt").to(device)
        a = encoder(**dyn).last_hidden_state[:, 0, :]
        b = encoder(**fixed).last_hidden_state[:, 0, :]
    gap = float((a - b).abs().max())
    print(f"  padding check: max |dynamic - fixed512| = {gap:.2e}")
    return gap


# --------------------------------------------------------------------------
# fingerprints and Tanimoto
# --------------------------------------------------------------------------
def fingerprint_sets(mols):
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

    morgan2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    morgan3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    feature = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())
    rdk = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)
    pairs = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
    return {
        "ECFP4": [morgan2.GetFingerprint(m) for m in mols],
        "ECFP6": [morgan3.GetFingerprint(m) for m in mols],
        "FCFP4": [feature.GetFingerprint(m) for m in mols],
        "RDKit": [rdk.GetFingerprint(m) for m in mols],
        "MACCS": [MACCSkeys.GenMACCSKeys(m) for m in mols],
        "AtomPair": [pairs.GetFingerprint(m) for m in mols],
    }


def tanimoto_matrix(fps) -> np.ndarray:
    from rdkit import DataStructs

    n = len(fps)
    sim = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        row = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        sim[i] = row
    np.fill_diagonal(sim, 1.0)
    return sim


# --------------------------------------------------------------------------
# comparisons
# --------------------------------------------------------------------------
def compare_to_tanimoto(cos: np.ndarray, sims: dict, k: int, sample_pairs: int, seed: int):
    """Correlation and neighbour overlap between the encoder's map and each fingerprint."""
    from scipy.stats import spearmanr

    n = cos.shape[0]
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=sample_pairs)
    j = rng.integers(0, n, size=sample_pairs)
    ok = i != j
    i, j = i[ok], j[ok]

    emb_nn = knn_indices(cos, k)
    rows = []
    for name, sim in sims.items():
        rho = spearmanr(cos[i, j], sim[i, j]).statistic
        fp_nn = knn_indices(sim, k)
        overlap = np.mean([len(set(a) & set(b)) / k for a, b in zip(emb_nn, fp_nn)])
        rows.append({"fingerprint": name, "spearman_vs_encoder_cosine": float(rho),
                     f"top{k}_neighbour_overlap": float(overlap),
                     "mean_tanimoto": float(sim[i, j].mean())})
        print(f"    {name:<10} spearman {rho:+.3f}   top-{k} overlap {overlap:.3f}   "
              f"mean Tanimoto {sim[i, j].mean():.3f}")
    return pd.DataFrame(rows)


def scaffold_tests(cos: np.ndarray, sims: dict, scaffolds: pd.Series, k: int,
                   n_shuffles: int, seed: int, min_members: int):
    """Scaffold = the molecule's family. Encoder vs every fingerprint, same test."""
    counts = scaffolds.value_counts()
    keep = scaffolds.isin(counts[counts >= min_members].index).to_numpy()
    idx = np.where(keep)[0]
    labels = scaffolds.to_numpy()[idx]
    print(f"    {len(idx)} molecules in {len(np.unique(labels))} scaffolds with "
          f">= {min_members} members")
    if len(idx) < 20:
        return pd.DataFrame()

    rows = []
    s = separation_scores(cos[np.ix_(idx, idx)], labels, k, n_shuffles, seed)
    rows.append({"space": "CheMLT-F encoder", **s})
    print(f"    {'CheMLT-F encoder':<20} {k}-NN scaffold agreement {s['knn_agreement']:.3f}  "
          f"(majority {s['majority_baseline']:.3f}, chance {s['shuffle_chance']:.3f})")
    for name, sim in sims.items():
        s = separation_scores(sim[np.ix_(idx, idx)], labels, k, 1, seed)
        rows.append({"space": f"Tanimoto {name}", **s})
        print(f"    {'Tanimoto ' + name:<20} {k}-NN scaffold agreement {s['knn_agreement']:.3f}")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path,
                    default=HERE / "BindingDB_5000_matched_pairs" / "pairs.csv")
    ap.add_argument("--outdir", type=Path, default=HERE / "molecular_out")
    ap.add_argument("--cache-dir", type=Path, default=HERE / ".model_cache")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-molecules", type=int, default=None)
    ap.add_argument("-k", "--k-neighbours", type=int, default=5)
    ap.add_argument("--min-scaffold", type=int, default=5)
    ap.add_argument("--sample-pairs", type=int, default=2_000_000)
    ap.add_argument("--n-shuffles", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")

    print(f"[1/5] ligands from {args.pairs}")
    raw = pd.read_csv(args.pairs)[["ligand_inchikey", "ligand_smiles"]].drop_duplicates(
        "ligand_inchikey").reset_index(drop=True)
    if args.max_molecules:
        raw = raw.head(args.max_molecules).copy()
    mols, keep = [], []
    for i, smi in enumerate(raw.ligand_smiles):
        m = Chem.MolFromSmiles(str(smi))
        if m is not None:
            mols.append(m)
            keep.append(i)
    mol_df = raw.iloc[keep].reset_index(drop=True)
    # canonical SMILES, exactly as the training pipeline prepares them
    mol_df["canonical_smiles"] = [Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
                                  for m in mols]
    mol_df["scaffold"] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]
    generic = []
    for m in mols:
        try:
            core = MurckoScaffold.GetScaffoldForMol(m)
            generic.append(Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core)))
        except Exception:
            generic.append("")
    mol_df["generic_scaffold"] = generic
    print(f"  {len(mol_df)} molecules parsed ({len(raw) - len(mol_df)} unparseable), "
          f"{mol_df.scaffold.nunique()} Bemis-Murcko scaffolds, "
          f"{mol_df.generic_scaffold.nunique()} generic")

    cache = args.outdir / "mol_embeddings.npz"
    if cache.exists() and not args.recompute and len(np.load(cache)["emb"]) == len(mol_df):
        print(f"[2/5] cached embeddings from {cache}")
        emb = np.load(cache)["emb"]
    else:
        print("[2/5] CheMLT-F molecule encoder")
        device = pick_device(args.device)
        encoder, tok = load_molecule_encoder(args.cache_dir, device)
        verify_padding(mol_df.canonical_smiles.tolist(), encoder, tok, device)
        emb = embed_molecules(mol_df.canonical_smiles.tolist(), encoder, tok,
                              device, args.batch_size)
        np.savez_compressed(cache, emb=emb)
        mol_df.to_csv(args.outdir / "molecules.csv", index=False)
    print(f"  embedding matrix: {emb.shape}")

    print("[3/5] encoder cosine and Tanimoto matrices")
    cos, _ = similarity_matrices(emb)
    iu = np.triu_indices(len(cos), k=1)
    print(f"  encoder cosine off-diagonal: mean {cos[iu].mean():.3f}, sd {cos[iu].std():.3f}")
    fps = fingerprint_sets(mols)
    sims = {}
    for name, fp in fps.items():
        t0 = time.time()
        sims[name] = tanimoto_matrix(fp)
        print(f"  {name:<10} Tanimoto matrix in {time.time()-t0:.0f}s, "
              f"mean {sims[name][iu].mean():.3f}")

    print(f"\n[4/5] does the encoder's similarity mean Tanimoto?")
    comparison = compare_to_tanimoto(cos, sims, args.k_neighbours, args.sample_pairs, args.seed)
    comparison.to_csv(args.outdir / "encoder_vs_tanimoto.csv", index=False)

    print(f"\n[5/5] scaffolds as labels (Bemis-Murcko)")
    scaffold_table = scaffold_tests(cos, sims, mol_df.scaffold, args.k_neighbours,
                                    args.n_shuffles, args.seed, args.min_scaffold)
    scaffold_table.to_csv(args.outdir / "scaffold_separation.csv", index=False)
    print(f"\n  generic scaffolds")
    generic_table = scaffold_tests(cos, sims, mol_df.generic_scaffold, args.k_neighbours,
                                   args.n_shuffles, args.seed, args.min_scaffold)
    generic_table.to_csv(args.outdir / "generic_scaffold_separation.csv", index=False)

    counts = mol_df.scaffold.value_counts()
    big = mol_df.scaffold.isin(counts[counts >= args.min_scaffold].index).to_numpy()
    order = np.where(big)[0][np.argsort(mol_df.scaffold.to_numpy()[big], kind="stable")]
    plot_matrix(cos, order, args.outdir / "molecule_cosine_matrix.png",
                f"CheMLT-F molecule map — {len(order)} ligands, ordered by scaffold",
                axis_label="molecule")
    plot_matrix(sims["ECFP4"], order, args.outdir / "ecfp4_tanimoto_matrix.png",
                "Same molecules and order — Tanimoto, ECFP4", axis_label="molecule")

    (args.outdir / "results.json").write_text(json.dumps({
        "n_molecules": int(len(mol_df)),
        "n_scaffolds": int(mol_df.scaffold.nunique()),
        "encoder_cosine_mean": float(cos[iu].mean()),
        "encoder_vs_tanimoto": comparison.to_dict(orient="records"),
        "scaffold": scaffold_table.to_dict(orient="records"),
        "generic_scaffold": generic_table.to_dict(orient="records"),
    }, indent=2, default=str))
    print(f"\n  wrote {args.outdir / 'results.json'}")


if __name__ == "__main__":
    main()
