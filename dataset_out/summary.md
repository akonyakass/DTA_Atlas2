# Dataset overview

5,000 matched Kd/IC50 pairs · 985 proteins · 3,998 ligands (BindingDB release 202611).

## Targets

| class | pairs | proteins | ligands | median pKd |
|---|---|---|---|---|
| kinase | 1476 | 294 | 806 | 7.54 |
| enzyme | 1402 | 255 | 1319 | 6.85 |
| unassigned | 1110 | 234 | 988 | 6.27 |
| nuclear receptor | 429 | 25 | 409 | 7.70 |
| epigenetic regulator | 280 | 50 | 246 | 6.89 |
| GPCR | 240 | 96 | 218 | 8.40 |
| ion channel | 34 | 19 | 32 | 6.63 |
| transporter | 29 | 12 | 26 | 7.60 |

The set is sparse: the median target has **2 ligands**, 422 targets have exactly one, and only 45 have twenty or more. The ten most-measured targets hold 21% of all pairs.

**Caveat for per-class results:** 80% of the *nuclear receptor* pairs come from a single protein, Nuclear receptor ROR-gamma. Class-level numbers for it describe one target's neighbourhood.

## Ligands

Drug-like with a long tail: median MW 460 (IQR 375–563, max 4376), median logP 3.6, 4 rings. 54% satisfy all four Lipinski rules; 26% break two or more; 22 have no ring at all.

Chemical series are shallow: **2,690 Bemis-Murcko scaffolds for 3,998 ligands**, 2,159 of them appearing once. Only 86 scaffolds have five or more members, which is the set the scaffold tests run on.


Most promiscuous compound: 170 targets; 376 ligands are measured against more than one.

Affinities: median pKd 7.06, median pIC50 6.78; for the same pair Kd runs +0.28 log units above IC50, so the two endpoints should not be pooled.
