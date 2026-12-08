# Hypothesis 1 — figure set

Each figure exists in `light/` (report) and `dark/` (slide deck), as 300 dpi PNG and vector
PDF. Regenerate everything with `python figures.py`; one figure with `--only tightness`.

Titles state the finding, subtitles state the method — so a figure can be read without its
caption. Colours come from a validated categorical palette (checked for colour-vision
deficiency and contrast in both themes); where seven classes had to be shown at once, the
figure uses small multiples with one highlight colour instead of seven competing hues.

| # | File | What it shows | Where it belongs |
|---|------|---------------|------------------|
| 01 | `01_class_projection` | t-SNE of the protein map, one panel per class. GPCRs are an island, nuclear receptors a knot, kinases spread wide. | Opening figure — the map is real |
| 02 | `02_label_types` | Neighbour agreement per label type (7 classes, EC, UniProt family, Pfam, subgroups) against label-shuffle chance. | What the map encodes |
| 03 | `03_subgroups` | Subgroup separation *inside* each group, with both the majority and the chance baseline. | The kinase-group result; the GPCR caveat |
| 04 | `04_classifiers` | Model battery, full 1536-d vs segment A, homologs held out. | Classification section |
| 05 | `05_confusion` | Out-of-fold confusion matrix — where each class's errors go. | Where it fails |
| 06 | `06_homology` | Sequence search vs embeddings, split by whether a homolog exists, plus the hybrid. | The headline result |
| 07 | `07_segment_artefact` | The padding/length artefact: a step at the segment boundary, not a length trend. | Methods caveat — needed for Hypothesis 2 |
| 08 | `08_tightness` | Within-class vs to-the-rest similarity per class. Kinases are the only negative gap. | Per-class discussion |
| 09 | `09_molecular` | Encoder cosine vs Tanimoto, fingerprint comparison, scaffold agreement. | Molecular side |
| 10 | `10_kinase_groups` | t-SNE of the 291 kinases alone, one panel per Manning group. TK, CMGC, AGC and STE each hold their own region. | Subgroup level — the figure Hypothesis 2 builds on |
| 11 | `11_kinase_group_agreement` | Per-group neighbour agreement among kinases only, against each group's own shuffle chance. | The number behind figure 10 |
| 12 | `12_dataset_composition` | Pairs and proteins per class, the ligands-per-target distribution, and pKd vs pIC50. | Data section — read before any result |
| 13 | `13_ligand_space` | MW/logP space with the Lipinski corner, scaffold family sizes, ligand size per target class. | Data section — the molecules |

Figures 10 and 11 are generic: `fig_kinase_groups(theme, outdir, group_name="GPCR")` gives the
same pair for GPCR classes, if that class ever has enough members per subgroup to be worth it.

Numbers behind every panel are in `hypothesis1_out/*.csv` and `molecular_out/*.csv`.
