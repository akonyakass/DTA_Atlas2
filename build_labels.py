#!/usr/bin/env python
"""
Build protein labels for the new BindingDB set, the same scheme as Week 11.

Stage 1  sequence -> UniProt accession, read out of the BindingDB release itself
         (column "UniProt (SwissProt) Primary ID of Target Chain 1" sits next to
         "BindingDB Target Chain Sequence 1", so no sequence search is needed).
Stage 2  accession -> annotation from the UniProt REST API, and from the family
         string the labels we actually test:

           group      the 7 benchmark classes
                      kinase, GPCR, nuclear receptor, ion channel, transporter,
                      epigenetic regulator, enzyme  (+ 'unassigned', kept separate)
           subgroup   inside a group: kinase groups (AGC, CAMK, CMGC, CK1, STE, TK,
                      TKL, RGC), GPCR classes A/B/C/F, NR1-NR6, channel and
                      transporter families, EC level 3 for the enzyme bin
           uniprot_family, pfam, ec2, ec3   the other label types from slide 9/11

UniProt's own family sentence already carries the Manning kinase groups
("Belongs to the protein kinase superfamily. CMGC Ser/Thr protein kinase family."),
the GPCR classes ("G-protein coupled receptor 1 family" = class A) and the nuclear
receptor subfamilies ("NR1 subfamily"), so the subgroup labels are read off an
independent source rather than hand-assigned.

Usage
  python build_labels.py --stage map     # streams the 9 GB TSV, ~ minutes
  python build_labels.py --stage annotate
  python build_labels.py                 # both
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_PAIRS = HERE / "BindingDB_5000_matched_pairs" / "pairs.csv"
DEFAULT_TSV_ZIP = Path.home() / "Desktop" / "senior project" / "datasets" / "BindingDB_All_202609_tsv.zip"
SEQ_COL, SWISS_COL, TREMBL_COL, NAME_COL = 40, 44, 49, 6   # 0-based, from the TSV header
UNIPROT_FIELDS = "accession,id,protein_name,protein_families,cc_similarity,ec,xref_pfam,keyword,length"


# --------------------------------------------------------------------------
# stage 1: sequence -> accession
# --------------------------------------------------------------------------
def map_sequences(pairs_csv: Path, tsv_zip: Path, out_csv: Path) -> pd.DataFrame:
    wanted = (
        pd.read_csv(pairs_csv).protein_sequence.dropna().astype(str).str.strip().str.upper()
    )
    wanted = set(wanted.unique())
    print(f"  {len(wanted)} unique sequences to map")
    if not tsv_zip.exists():
        raise SystemExit(f"BindingDB archive not found: {tsv_zip}")

    found: dict[str, dict] = {}
    seen = 0
    t0 = time.time()
    with zipfile.ZipFile(tsv_zip) as zf:
        inner = zf.namelist()[0]
        with zf.open(inner) as raw:
            raw.readline()  # header
            for line in raw:
                seen += 1
                if seen % 2_000_000 == 0:
                    print(f"    {seen/1e6:.0f}M rows, {len(found)} mapped, "
                          f"{time.time()-t0:.0f}s", flush=True)
                parts = line.decode("utf-8", "replace").rstrip("\n").split("\t")
                if len(parts) <= TREMBL_COL:
                    continue
                seq = parts[SEQ_COL].strip().upper()
                if not seq or seq not in wanted or seq in found:
                    continue
                found[seq] = {
                    "sequence": seq,
                    "accession": parts[SWISS_COL].strip() or parts[TREMBL_COL].strip(),
                    "source": "swissprot" if parts[SWISS_COL].strip() else "trembl",
                    "bindingdb_target_name": parts[NAME_COL].strip(),
                }
                if len(found) == len(wanted):
                    print("    all sequences mapped, stopping early")
                    break

    df = pd.DataFrame(found.values())
    df["accession"] = df.accession.map(clean_accession)
    df = df[df.accession.astype(bool)]
    df.to_csv(out_csv, index=False)
    print(f"  mapped {len(df)}/{len(wanted)} sequences "
          f"({(df.source == 'swissprot').sum()} SwissProt) -> {out_csv}")
    return df


# --------------------------------------------------------------------------
# stage 2: accession -> annotation
# --------------------------------------------------------------------------
ACC_RE = re.compile(r"[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}")


def clean_accession(value) -> str:
    """BindingDB sometimes lists several IDs in one cell ('P63316 P15149'); take the first."""
    m = ACC_RE.search(str(value or ""))
    return m.group(0) if m else ""


def fetch_uniprot(accessions: list[str], batch: int = 90) -> pd.DataFrame:
    rows = []
    for i in range(0, len(accessions), batch):
        chunk = [clean_accession(a) for a in accessions[i : i + batch]]
        chunk = [a for a in chunk if a]
        url = (
            "https://rest.uniprot.org/uniprotkb/accessions?"
            + urllib.parse.urlencode(
                {"accessions": ",".join(chunk), "fields": UNIPROT_FIELDS, "format": "json"}
            )
        )
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = json.load(resp)
        except urllib.error.HTTPError as err:   # one bad id must not lose the batch
            print(f"    batch {i} failed ({err.code}), retrying one by one", flush=True)
            payload = {"results": []}
            for acc in chunk:
                one = ("https://rest.uniprot.org/uniprotkb/accessions?"
                       + urllib.parse.urlencode({"accessions": acc,
                                                 "fields": UNIPROT_FIELDS, "format": "json"}))
                try:
                    with urllib.request.urlopen(one, timeout=60) as resp:
                        payload["results"] += json.load(resp).get("results", [])
                except urllib.error.HTTPError:
                    print(f"      skipped {acc}")
                time.sleep(0.1)
        for entry in payload.get("results", []):
            families, ec = [], []
            for c in entry.get("comments", []):
                if c.get("commentType") == "SIMILARITY":
                    families += [t.get("value", "") for t in c.get("texts", [])]
            protein = entry.get("proteinDescription", {}).get("recommendedName", {})
            for e in protein.get("ecNumbers", []):
                ec.append(e.get("value", ""))
            rows.append({
                "accession": entry.get("primaryAccession"),
                "entry_name": entry.get("uniProtkbId"),
                "protein_name": protein.get("fullName", {}).get("value", ""),
                "family_text": " ".join(families),
                "ec": ";".join(ec),
                "keywords": ";".join(k.get("name", "") for k in entry.get("keywords", [])),
                "pfam": ";".join(
                    x.get("id", "") for x in entry.get("uniProtKBCrossReferences", [])
                    if x.get("database") == "Pfam"
                ),
            })
        print(f"    {min(i+batch, len(accessions))}/{len(accessions)} accessions", flush=True)
        time.sleep(0.2)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# label rules
# --------------------------------------------------------------------------
KINASE_GROUPS = ["AGC", "CAMK", "CMGC", "CK1", "STE", "TKL", "RGC", "NEK", "WNK"]
GPCR_CLASS = {"1": "class A", "2": "class B", "3": "class C", "4": "class D", "5": "class E"}
EPIGENETIC = re.compile(
    r"histone deacetylase|sirtuin|histone-lysine n-methyltransferase|bromodomain|"
    r"histone acetyltransferase|jmjc|lysine-specific demethylase|dna methyltransferase|"
    r"protein arginine n-methyltransferase", re.I)
# Channels and transporters are identified by UniProt's TC (Transporter Classification)
# number, which it writes into the family sentence: 1.A.* = channels, 2.A.* = secondary
# carriers, 3.A.* = primary active transporters (ABC, P-type ATPases).
#
# The earlier rule used the keyword substring "Transport", which also matches "mRNA
# transport", "Protein transport" and "Lipid transport" -- that put importins, eIF4A/4E,
# FABPs, transthyretin and splicing factors in the transporter class. Keywords are now
# matched as whole tokens, and only ones that mean the protein IS the channel/carrier.
TC_CHANNEL = re.compile(r"TC 1\.A\.")
TC_TRANSPORT = re.compile(r"TC [23]\.A\.")
CHANNEL_FAMILY = re.compile(
    r"ligand-gated ion channel|glutamate-gated ion channel|\b\w+ channel(?: \w+)? family|"
    r"P2X receptor family|InsP3 receptor family|ryanodine receptor|transient receptor|"
    r"chloride channel|aquaporin", re.I)
TRANSPORT_FAMILY = re.compile(
    r"ABC transporter superfamily|major facilitator superfamily|solute carrier|"
    r"symporter|antiporter|cation transport ATPase|amino acid[- ]polyamine[- ]organocation|"
    r"nucleoside transporter|drug/metabolite transporter", re.I)
CHANNEL_KEYWORDS = {"Ion channel", "Voltage-gated channel", "Ligand-gated ion channel",
                    "Calcium channel", "Potassium channel", "Sodium channel",
                    "Chloride channel", "Proton channel", "Porin"}
TRANSPORT_KEYWORDS = {"Symport", "Antiport", "Amino-acid transport", "Sugar transport",
                      "Neurotransmitter transport", "Phosphate transport"}


def family_head(fam: str) -> str:
    """'Belongs to the sodium:neurotransmitter symporter (SNF) (TC 2.A.22) family' -> the name."""
    head = re.sub(r"^.*?belongs to the ", "", fam, flags=re.I)
    head = re.split(r"\(TC |\. ", head)[0]
    return re.sub(r"\s*family\s*$", "", head).strip()[:40] or "unspecified"


def classify(row) -> tuple[str, str]:
    """Return (group, subgroup). Rules read UniProt's own family sentence."""
    fam = (row.family_text or "")
    kw = (row.keywords or "")
    name = (row.protein_name or "")
    text = f"{fam} {name}"

    # A viral genome polyprotein is one sequence carrying many unrelated functions (HCV
    # NS3 protease, the p7 viroporin, ...). It is not a member of any one target class,
    # and at 3,000+ aa it is also past the model's 1,024-token input, so it stays out --
    # the same decision as the Week-11 cleanup, which removed entries fitting no class.
    if re.search(r"polyprotein", text, re.I):
        return "unassigned", "viral polyprotein"

    if EPIGENETIC.search(text):
        head = fam.split(".")[1].strip() if "." in fam else fam[:40]
        return "epigenetic regulator", head or "unspecified"

    if "protein kinase superfamily" in fam.lower():
        for g in KINASE_GROUPS:
            if re.search(rf"\b{g}\b", fam):
                return "kinase", g
        if re.search(r"\bTyr protein kinase family\b", fam):
            return "kinase", "TK"
        return "kinase", "other/unassigned"

    # UniProt's wording is "G protein-coupled receptor 1 family" (class A), 2 = B, 3 = C
    m = re.search(r"G[- ]protein[- ]coupled receptor (\d) family", fam, re.I)
    if m:
        return "GPCR", GPCR_CLASS.get(m.group(1), f"class {m.group(1)}")
    if "frizzled" in fam.lower() or "smoothened" in fam.lower():
        return "GPCR", "class F"
    if re.search(r"G[- ]protein[- ]coupled receptor", kw, re.I):
        return "GPCR", "unassigned"

    if "nuclear hormone receptor family" in fam.lower():
        nr = re.search(r"\b(NR\d)\b", fam)
        return "nuclear receptor", nr.group(1) if nr else "unassigned"

    keywords = {k.strip() for k in kw.split(";")}

    # channels before transporters: CFTR sits in the ABC transporter superfamily but is
    # a chloride channel, and the benchmark counts it as one
    if TC_CHANNEL.search(fam) or CHANNEL_FAMILY.search(fam) or (keywords & CHANNEL_KEYWORDS):
        return "ion channel", family_head(fam)

    if TC_TRANSPORT.search(fam) or TRANSPORT_FAMILY.search(fam) or (keywords & TRANSPORT_KEYWORDS):
        return "transporter", family_head(fam)

    if row.ec:
        return "enzyme", ".".join(str(row.ec).split(";")[0].split(".")[:3])

    return "unassigned", "unassigned"


def derive_labels(mapped: pd.DataFrame, anno: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    df = mapped.merge(anno, on="accession", how="left")
    for col in ["family_text", "keywords", "protein_name", "ec", "pfam"]:
        df[col] = df[col].fillna("")
    groups, subgroups = zip(*(classify(r) for r in df.itertuples()))
    df["group"] = groups
    df["subgroup"] = subgroups
    df["uniprot_family"] = (
        df.family_text.str.replace("Belongs to the ", "", regex=False)
        .str.split(".").str[0].str.strip().replace("", pd.NA)
    )
    df["pfam1"] = df.pfam.str.split(";").str[0].replace("", pd.NA)
    df["ec2"] = df.ec.str.split(";").str[0].str.split(".").str[:2].str.join(".").replace("", pd.NA)
    df["ec3"] = df.ec.str.split(";").str[0].str.split(".").str[:3].str.join(".").replace("", pd.NA)
    df.to_csv(out_csv, index=False)

    print("\n  group counts")
    for g, n in df.group.value_counts().items():
        print(f"    {g:<24} {n:>4}")
    print("\n  subgroups inside the big groups")
    for g in ["kinase", "GPCR", "nuclear receptor"]:
        part = df[df.group == g]
        if len(part):
            counts = ", ".join(f"{s}:{n}" for s, n in part.subgroup.value_counts().items())
            print(f"    {g:<18} {counts}")
    print(f"\n  wrote {out_csv}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    ap.add_argument("--tsv-zip", type=Path, default=DEFAULT_TSV_ZIP)
    ap.add_argument("--outdir", type=Path, default=HERE / "labels")
    ap.add_argument("--stage", choices=["map", "annotate", "all"], default="all")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    map_csv = args.outdir / "sequence_to_uniprot.csv"
    anno_csv = args.outdir / "uniprot_annotation.csv"
    labels_csv = args.outdir / "protein_labels.csv"

    if args.stage in ("map", "all"):
        print("[1/2] sequence -> UniProt accession (streaming the BindingDB release)")
        if map_csv.exists():
            print(f"  {map_csv} exists, reusing it")
        else:
            map_sequences(args.pairs, args.tsv_zip, map_csv)

    if args.stage in ("annotate", "all"):
        print("[2/2] UniProt annotation -> labels")
        mapped = pd.read_csv(map_csv)
        if anno_csv.exists():
            anno = pd.read_csv(anno_csv)
            print(f"  {anno_csv} exists, reusing {len(anno)} entries")
        else:
            anno = fetch_uniprot(sorted(mapped.accession.dropna().unique().tolist()))
            anno.to_csv(anno_csv, index=False)
            print(f"  wrote {anno_csv} ({len(anno)} entries)")
        derive_labels(mapped, anno, labels_csv)


if __name__ == "__main__":
    main()
