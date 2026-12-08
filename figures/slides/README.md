# Slide figures

The chart only — no title, no caption, no arrows. The slide carries the words.
Each one is a PNG (220 dpi, white background) and a PDF (vector, for print).

Colour means the same thing in every figure:

| colour | meaning |
|---|---|
| blue | the CheMLT-F embedding — ours |
| orange | the classical method (sequence search, chemical fingerprints) |
| grey | a baseline (shuffled labels, biggest class, length only) |

| file | what it shows | one-line headline you could put on the slide |
|---|---|---|
| `s01_proteins_per_class` | 751 labelled proteins by class | kinases and enzymes are most of the data |
| `s02_measurements_per_class` | 5,000 measurements by class | the same imbalance in the measurements |
| `s03_molecules_per_protein` | how many ligands each target has | 422 of 985 targets have exactly one |
| `s04_ligand_weight` | molecular weight of the 3,998 ligands | ordinary drug-like molecules |
| `s05_neighbour_agreement` | 5 nearest proteins share the class | 83% against 29% for shuffled labels |
| `s06_other_annotations` | the same test on 4 other annotations | it is not an artefact of our own labels |
| `s07_inside_each_class` | subgroups inside each class | it works below the class level too |
| `s08_kinase_groups` | the 8 Manning kinase groups | 67% against 17% |
| `s09_clustering_ari` | clustering agreement (ARI) | Ward 0.47, sequence identity 0.73, random 0.00 |
| `s10_cluster_composition` | what is in each of the 7 clusters | GPCRs come out pure; kinases split into four |
| `s11_classifier` | balanced accuracy, relatives held out | 84%, against 21% for a majority guess |
| `s12_recall_per_class` | recall per class | epigenetic regulators are the weak class |
| `s13_with_and_without_relatives` | embedding vs sequence search, 3 cases | sequence search wins where it can run |
| `s14_how_many_have_relatives` | 542 vs 178 | 178 proteins sequence search cannot help |
| `s15_padding_effect` | similarity, full vector vs first half | the padded half inflates every similarity |
| `s16_how_many_are_padded` | 855 vs 130 proteins | 87% of proteins never fill the second window |
| `s17_similarity_matrix` | 751 × 751 embedding similarity | dark blocks on the diagonal = families found |
| `s18_sequence_identity_matrix` | 751 × 751 sequence identity | the same picture, sharper and emptier |
| `s19_molecules` | scaffold agreement, encoder vs 6 fingerprints | on molecules the classical method wins |
| `s19b_molecules_short` | the same, cut to 3 bars for a half-width slot | 62% against 80% for a fingerprint |
| `s20_class_tightness` | how tight each class sits | kinases are recognised best yet sit far apart |
| `s21_cluster_contents` | cluster × family, shaded by share of the cluster | four clusters are 95–100% one family |
| `s22_cluster_sweep` | agreement as the number of clusters grows | sequence identity holds its level, the embedding decays |
| `s23_weight_vs_logp` | weight against cLogP, Lipinski limits dashed | ordinary drug-like chemical space |
| `s24_scaffold_sizes` | scaffolds by how many ligands share them | 2,159 of 2,690 scaffolds have one ligand |

Regenerate: `./.venv-arm/bin/python slide_figures.py` (or `./run_all.sh`, step 8).

## Metrics, and which one to quote

`verify_slide_metrics.py` recomputes the "map against the old method" comparison in
both metrics and checks whether the two protein groups compose into the whole:

- **plain accuracy** (share of the 720 called correctly) composes exactly — 542 × 0.94
  + 178 × 0.79 = 720 × 0.90 — so it is what the 542 / 178 / 720 table quotes.
- **balanced accuracy** (the five families weighted equally) does not compose across
  those groups, because each contains a different mix of families. It is the stricter
  number and is what the cross-validated classifier table quotes.

Quoting one in a cell beside the other is what made 0.90 and 0.57 look as though they
should average to 0.86. They never could: different metric, and different method.
