#!/usr/bin/env python
"""
What is actually in the dataset — targets, ligands, scaffolds, affinities.

The report needs this before any result: a reader has to know that the median target has
two ligands before they can read a density argument, and that 84% of the "nuclear receptor"
pairs are one protein before they read a per-class number.

Writes to dataset_out/
  targets_by_class.csv      pairs / proteins / ligands per target class
  top_targets.csv           the most-measured targets, with class and median affinity
  ligand_properties.csv     per-ligand MW, logP, TPSA, rings, Lipinski violations
  scaffold_families.csv     Bemis-Murcko scaffolds with >1 member, and what they bind
  promiscuous_ligands.csv   compounds measured against many targets
  summary.md                the numbers in prose, ready to paste into the report

Usage
  python dataset_overview.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def load(pairs_csv: Path, labels_csv: Path, molecules_csv: Path):
    pairs = pd.read_csv(pairs_csv)
    pairs["sequence"] = pairs.protein_sequence.astype(str).str.upper().str.strip()
    lab = pd.read_csv(labels_csv).fillna("")
    lab["sequence"] = lab.sequence.astype(str).str.upper().str.strip()
    p = pairs.merge(lab[["sequence", "protein_name", "accession", "group", "subgroup"]]
                    .drop_duplicates("sequence"), on="sequence", how="left")
    mols = pd.read_csv(molecules_csv) if molecules_csv.exists() else None
    return p, mols


def ligand_properties(mols: pd.DataFrame) -> pd.DataFrame:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    out = mols.copy()
    m = [Chem.MolFromSmiles(s) for s in out.canonical_smiles]
    out["MW"] = [Descriptors.MolWt(x) for x in m]
    out["logP"] = [Descriptors.MolLogP(x) for x in m]
    out["TPSA"] = [Descriptors.TPSA(x) for x in m]
    out["heavy_atoms"] = [x.GetNumHeavyAtoms() for x in m]
    out["rings"] = [rdMolDescriptors.CalcNumRings(x) for x in m]
    out["aromatic_rings"] = [rdMolDescriptors.CalcNumAromaticRings(x) for x in m]
    out["HBD"] = [rdMolDescriptors.CalcNumHBD(x) for x in m]
    out["HBA"] = [rdMolDescriptors.CalcNumHBA(x) for x in m]
    out["rotatable"] = [rdMolDescriptors.CalcNumRotatableBonds(x) for x in m]
    out["lipinski_violations"] = ((out.MW > 500).astype(int) + (out.logP > 5).astype(int)
                                  + (out.HBD > 5).astype(int) + (out.HBA > 10).astype(int))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path,
                    default=HERE / "BindingDB_5000_matched_pairs" / "pairs.csv")
    ap.add_argument("--labels", type=Path, default=HERE / "labels" / "protein_labels.csv")
    ap.add_argument("--molecules", type=Path, default=HERE / "molecular_out" / "molecules.csv")
    ap.add_argument("--outdir", type=Path, default=HERE / "dataset_out")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    p, mols = load(args.pairs, args.labels, args.molecules)
    print(f"[1/5] {len(p)} pairs · {p.sequence.nunique()} proteins · "
          f"{p.ligand_inchikey.nunique()} ligands")

    # ---- targets ---------------------------------------------------------
    by_class = (p.groupby("group")
                .agg(pairs=("pair_id", "size"), proteins=("sequence", "nunique"),
                     ligands=("ligand_inchikey", "nunique"),
                     median_pKd=("pKd_median", "median"))
                .sort_values("pairs", ascending=False))
    by_class.to_csv(args.outdir / "targets_by_class.csv")
    print("\n[2/5] pairs per target class")
    for g, r in by_class.iterrows():
        print(f"    {str(g):<22} {int(r.pairs):>5} pairs  {int(r.proteins):>4} proteins  "
              f"{int(r.ligands):>5} ligands  median pKd {r.median_pKd:.2f}")

    top = (p.groupby(["protein_name", "group", "subgroup"])
           .agg(ligands=("ligand_inchikey", "nunique"), pairs=("pair_id", "size"),
                median_pKd=("pKd_median", "median"))
           .sort_values("ligands", ascending=False).head(args.top))
    top.to_csv(args.outdir / "top_targets.csv")

    per_target = p.groupby("sequence").ligand_inchikey.nunique()
    per_ligand = p.groupby("ligand_inchikey").sequence.nunique()
    concentration = {
        "median_ligands_per_target": float(per_target.median()),
        "mean_ligands_per_target": float(per_target.mean()),
        "targets_with_one_ligand": int((per_target == 1).sum()),
        "targets_with_20_or_more": int((per_target >= 20).sum()),
        "top10_target_share_of_pairs": float(
            p.protein_name.value_counts().head(10).sum() / len(p)),
        "ligands_hitting_more_than_one_target": int((per_ligand > 1).sum()),
        "max_targets_for_one_ligand": int(per_ligand.max()),
    }
    print(f"\n[3/5] sparsity: median {concentration['median_ligands_per_target']:.0f} ligands "
          f"per target, {concentration['targets_with_one_ligand']} targets have exactly one, "
          f"top 10 targets hold {concentration['top10_target_share_of_pairs']:.0%} of pairs")

    # one target dominating a class is a caveat the report has to carry
    dominance = []
    for g, sub in p.groupby("group"):
        counts = sub.protein_name.value_counts()
        if len(counts):
            dominance.append({"group": g, "pairs": len(sub), "top_target": counts.index[0],
                              "top_target_pairs": int(counts.iloc[0]),
                              "top_target_share": float(counts.iloc[0] / len(sub))})
    dom = pd.DataFrame(dominance).sort_values("top_target_share", ascending=False)
    dom.to_csv(args.outdir / "class_dominance.csv", index=False)
    worst = dom.iloc[0]
    print(f"    most concentrated class: {worst.group} — {worst.top_target_share:.0%} of its "
          f"pairs are {worst.top_target}")

    promiscuous = (p.groupby("ligand_inchikey")
                   .agg(targets=("sequence", "nunique"),
                        classes=("group", lambda s: ", ".join(
                            f"{g}:{n}" for g, n in s.value_counts().head(3).items())),
                        smiles=("ligand_smiles", "first"))
                   .sort_values("targets", ascending=False).head(args.top))
    promiscuous.to_csv(args.outdir / "promiscuous_ligands.csv")

    # ---- ligands ---------------------------------------------------------
    props = scaffolds = None
    if mols is not None:
        print("\n[4/5] ligand properties")
        props = ligand_properties(mols)
        props.to_csv(args.outdir / "ligand_properties.csv", index=False)
        for c in ["MW", "logP", "TPSA", "heavy_atoms", "rings", "aromatic_rings"]:
            s = props[c]
            print(f"    {c:<15} median {s.median():8.1f}   IQR {s.quantile(.25):.1f}–"
                  f"{s.quantile(.75):.1f}   max {s.max():.1f}")
        print(f"    {(props.lipinski_violations == 0).mean():.0%} pass all four Lipinski "
              f"rules, {(props.lipinski_violations >= 2).mean():.0%} break two or more")

        scaf = props.scaffold.value_counts()
        families = scaf[scaf > 1]
        inchi2scaf = dict(zip(props.ligand_inchikey, props.scaffold))
        p["scaffold"] = p.ligand_inchikey.map(inchi2scaf)
        rows = []
        for s, n in families.head(60).items():
            sub = p[p.scaffold == s]
            rows.append({"scaffold": s, "ligands": int(n),
                         "binds": ", ".join(f"{g}:{v}" for g, v
                                            in sub.group.value_counts().head(3).items()),
                         "top_target": (sub.protein_name.value_counts().index[0]
                                        if len(sub) else "")})
        scaffolds = pd.DataFrame(rows)
        scaffolds.to_csv(args.outdir / "scaffold_families.csv", index=False)
        print(f"\n[5/5] {props.scaffold.nunique()} scaffolds for {len(props)} ligands; "
              f"{int((scaf == 1).sum())} appear once; "
              f"top 15 cover {scaf.head(15).sum()/len(props):.0%}")

    # ---- prose -----------------------------------------------------------
    md = [f"# Dataset overview\n",
          f"{len(p):,} matched Kd/IC50 pairs · {p.sequence.nunique()} proteins · "
          f"{p.ligand_inchikey.nunique():,} ligands (BindingDB release 202611).\n",
          "## Targets\n", "| class | pairs | proteins | ligands | median pKd |",
          "|---|---|---|---|---|"]
    for g, r in by_class.iterrows():
        md.append(f"| {g} | {int(r.pairs)} | {int(r.proteins)} | {int(r.ligands)} | "
                  f"{r.median_pKd:.2f} |")
    md += [f"\nThe set is sparse: the median target has "
           f"**{concentration['median_ligands_per_target']:.0f} ligands**, "
           f"{concentration['targets_with_one_ligand']} targets have exactly one, and only "
           f"{concentration['targets_with_20_or_more']} have twenty or more. The ten "
           f"most-measured targets hold {concentration['top10_target_share_of_pairs']:.0%} "
           f"of all pairs.\n",
           f"**Caveat for per-class results:** {worst.top_target_share:.0%} of the "
           f"*{worst.group}* pairs come from a single protein, {worst.top_target}. "
           f"Class-level numbers for it describe one target's neighbourhood.\n"]
    if props is not None:
        md += ["## Ligands\n",
               f"Drug-like with a long tail: median MW {props.MW.median():.0f} "
               f"(IQR {props.MW.quantile(.25):.0f}–{props.MW.quantile(.75):.0f}, "
               f"max {props.MW.max():.0f}), median logP {props.logP.median():.1f}, "
               f"{props.rings.median():.0f} rings. "
               f"{(props.lipinski_violations == 0).mean():.0%} satisfy all four Lipinski "
               f"rules; {(props.lipinski_violations >= 2).mean():.0%} break two or more; "
               f"{int((props.rings == 0).sum())} have no ring at all.\n",
               f"Chemical series are shallow: **{props.scaffold.nunique():,} Bemis-Murcko "
               f"scaffolds for {len(props):,} ligands**, "
               f"{int((props.scaffold.value_counts() == 1).sum()):,} of them appearing once. "
               f"Only {int((props.scaffold.value_counts() >= 5).sum())} scaffolds have five "
               f"or more members, which is the set the scaffold tests run on.\n"]
    md += [f"\nMost promiscuous compound: {int(concentration['max_targets_for_one_ligand'])} "
           f"targets; {concentration['ligands_hitting_more_than_one_target']} ligands are "
           f"measured against more than one.\n",
           f"Affinities: median pKd {p.pKd_median.median():.2f}, median pIC50 "
           f"{p.pIC50_median.median():.2f}; for the same pair Kd runs "
           f"{(p.pKd_median - p.pIC50_median).median():+.2f} log units above IC50, so the "
           f"two endpoints should not be pooled.\n"]
    (args.outdir / "summary.md").write_text("\n".join(md))
    print(f"\n  wrote {args.outdir}/ (summary.md + 6 CSVs)")


if __name__ == "__main__":
    main()
