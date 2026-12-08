# DTA Atlas II — Course Project

> **Project status:** Hypothesis 1 analysis is included. Hypotheses 2 and 3 are awaiting the other team members. The course requires a neural network trained by the group; verify and document how the completed project satisfies this requirement.

> **Data not included.** BindingDB inputs and record-level derived files are excluded. The existing results can be inspected, but a clean checkout cannot currently reproduce them without the original matched-pairs file and labels. See [Data and reproducibility](#data-and-reproducibility).


Is the CheMLT-F embedding map meaningful, and what does it encode?
Run on the new BindingDB set: 5,000 matched Kd/IC50 pairs, **985 proteins**, **3,998 ligands**.

## Team workflow

- Hypothesis 1: existing scripts and results in the repository root.
- Hypothesis 2: add work under [`hypotheses/hypothesis-2/`](hypotheses/hypothesis-2/README.md).
- Hypothesis 3: add work under [`hypotheses/hypothesis-3/`](hypotheses/hypothesis-3/README.md).

Each student should create a branch from `main`, commit their own work, push the branch, and open a pull request for review. See [CONTRIBUTING.md](CONTRIBUTING.md) for commands and a checklist.

## Data and reproducibility

The source data and record-level derived files are not in this repository. The scripts expect `BindingDB_5000_matched_pairs/pairs.csv`, and `build_labels.py` also needs the BindingDB TSV archive and UniProt annotations. The original notes identify release 202611 and a 5,000-pair sample with random seed 42, but the matched-pair construction and exact ordering are not provided here; the sample cannot be independently reconstructed from these details alone. The script currently defaults to a local path for a 202609 archive: use `python build_labels.py --help` and supply `--tsv-zip` explicitly after confirming the correct release and source data. Download information: [BindingDB](https://www.bindingdb.org/rwd/bind/downloads/). Check its terms before redistributing data.

The repository includes aggregate results, plots, and cached embedding arrays. Cache files do not replace the omitted input records. `run_all.sh` expects `.venv-arm/bin/python`; its optional MMseqs2 location under `tools/` is not included. Install MMseqs2 separately and ensure `mmseqs` is on `PATH` for sequence comparisons; otherwise those steps may be skipped. The model checkpoint is downloaded separately from Hugging Face. Review the scripts and input paths before running the complete pipeline.

```bash
python3 -m venv .venv-arm
./.venv-arm/bin/pip install -r requirements.txt
./.venv-arm/bin/python build_labels.py --help
./.venv-arm/bin/python hypothesis1_protein_map.py --help
```

The pinned dependencies and the full pipeline have not been verified on a fresh machine. `run_all.sh --fresh` deletes its MMseqs cache directories before recomputing them.

## The pipeline

| step | script | what it does | time |
|---|---|---|---|
| 1 | `build_labels.py` | sequence → UniProt accession (streams the 9 GB BindingDB TSV), then UniProt → 7 classes + subgroups | 1 min, then cached |
| 2 | `hypothesis1_protein_map.py` | embeds the proteins with CheMLT-F's protein encoder; cosine/Euclidean matrices; neighbour tests; MMseqs2 baseline | 2 min, embeddings cached |
| 3 | `classification_tests.py` | classifier battery on MMseqs2 30%-identity splits; per-class recall; homolog-removed comparison | 2 min |
| 4 | `molecular_map.py` | embeds the ligands with the SMILES encoder; Tanimoto over six fingerprints; Bemis-Murcko scaffolds | 2 min, cached |
| 5 | `dataset_overview.py` | what is in the data: targets, ligands, scaffolds, affinities → `dataset_out/` incl. `summary.md` | 20 s |
| 6 | `figures.py` | 13 figures, light + dark, PNG + PDF | 1 min |

Model weights (385 MB) download once from Hugging Face into `.model_cache/`.
The GitHub copies of the checkpoint are Git LFS stubs — use the Hugging Face ones.

## Output

```
dataset_out/      summary.md (prose for the report) + per-class, per-target, per-scaffold CSVs
labels/           protein_labels.csv — sequence, group, subgroup, UniProt family, Pfam, EC
hypothesis1_out/  embeddings.npz, matrices.npz, and one CSV per test
molecular_out/    mol_embeddings.npz, encoder_vs_tanimoto.csv, scaffold_separation.csv
figures/          light/ and dark/, 13 figures each — see figures/README.md
```

## What is in the data

5,000 pairs over 985 proteins and 3,998 ligands. Kinases (1,476 pairs) and enzymes (1,402)
dominate; GPCRs, ion channels and transporters are thin. **The median target has 2 ligands**,
422 targets have exactly one, and the ten most-measured targets hold 21% of all pairs — that
sparsity is what Hypothesis 2 is about. **80% of the nuclear-receptor pairs are RORγ alone**,
so per-class numbers for it describe one target's neighbourhood.

Ligands are drug-like with a long tail (median MW 460, logP 3.6, 4 rings; 54% satisfy all four
Lipinski rules; the largest is 4,376 Da). Chemical series are shallow: 2,690 Bemis-Murcko
scaffolds for 3,998 ligands, 2,159 of them singletons, only 86 with five or more members.
Full numbers in `dataset_out/summary.md`.

## Headline results

- The map encodes family: 5-NN class agreement **0.828** against 0.291 chance.
- Inside the kinases, the Manning groups separate: **0.669** against 0.17 chance (TK alone 0.91).
- Sequence search still wins where a homolog exists (**0.977** vs 0.896), but the embeddings
  carry the 178 proteins that have none, and the hybrid reaches **0.921**.
- Molecules: the encoder groups scaffolds far above chance (0.619 vs 0.018) but below every
  fingerprint (0.72–0.80), and its cosine only loosely tracks Tanimoto (ρ 0.20–0.33).
- **Half of the 1536-d protein vector is a padding constant** for any protein under ~1,150 aa.
  Every result is reported for segment A as well, and segment A is never worse. Hypothesis 2's
  density score should be computed on segment A.


