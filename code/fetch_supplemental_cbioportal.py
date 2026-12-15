#!/usr/bin/env python3
"""
Fetch supplemental official public cBioPortal DataHub & REST API files for study (Study)
into _WORK/01_raw_data/supplemental/ without altering any of the 19 frozen initial files.
All downloaded breast-filtered files are hashed (SHA-256) into _WORK/06_verification/raw_data_sha256.json
and _WORK/03_results/raw_data_sha256.json.
"""
import gzip
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
SUPP_DIR = RAW_DIR / "supplemental"
SUPP_DIR.mkdir(parents=True, exist_ok=True)
VERIF_DIR = BASE_DIR / "_WORK/06_verification"
VERIF_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; study-Public-Data-Pipeline/1.0)",
    "Content-Type": "application/json",
    "Accept": "application/json",
}

KEY_GENES = [
    "TP53", "PIK3CA", "ERBB2", "ESR1", "GATA3", "CDH1", "PTEN", "AKT1",
    "MAP3K1", "KMT2C", "ARID1A", "NF1", "RB1", "BRCA1", "BRCA2", "PALB2",
    "MYC", "CCND1", "FGFR1", "CDKN2A", "MDM2", "KRAS", "ERBB3", "FOXA1",
    "TBX3", "CBFB", "RUNX1", "NCOR1", "SF3B1", "ATM", "CHEK2", "NOTCH1",
    "EGFR", "MET", "PIK3R1", "STK11", "KEAP1", "SETD2", "BARD1", "RAD51C",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def get_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": HEADERS["User-Agent"]})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def post_json(url: str, payload: dict, timeout: int = 120):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=HEADERS, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_entrez_ids(genes: list[str]) -> dict[int, str]:
    url = "https://www.cbioportal.org/api/genes/fetch?geneIdType=HUGO_GENE_SYMBOL"
    res = post_json(url, genes)
    return {int(x["entrezGeneId"]): x["hugoGeneSymbol"] for x in res}


def fetch_mutations_api(mp_id: str, sample_ids: list[str], entrez_map: dict[int, str], out_gz: Path) -> int:
    url = f"https://www.cbioportal.org/api/molecular-profiles/{mp_id}/mutations/fetch?projection=SUMMARY"
    entrez_ids = sorted(entrez_map.keys())
    rows = []
    chunk = 1000
    for i in range(0, len(sample_ids), chunk):
        s_chunk = sample_ids[i:i + chunk]
        data = post_json(url, {"sampleIds": s_chunk, "entrezGeneIds": entrez_ids})
        for x in data:
            rows.append({
                "SAMPLE_ID": x.get("sampleId", ""),
                "PATIENT_ID": x.get("patientId", ""),
                "HUGO_SYMBOL": entrez_map.get(int(x["entrezGeneId"]), str(x["entrezGeneId"])),
                "MUTATION_TYPE": x.get("mutationType", ""),
                "PROTEIN_CHANGE": x.get("proteinChange", ""),
                "VARIANT_TYPE": x.get("variantType", ""),
                "MUTATION_STATUS": x.get("mutationStatus", ""),
            })
    df = pd.DataFrame(rows, columns=["SAMPLE_ID", "PATIENT_ID", "HUGO_SYMBOL", "MUTATION_TYPE", "PROTEIN_CHANGE", "VARIANT_TYPE", "MUTATION_STATUS"])
    df.to_csv(out_gz, sep="\t", index=False, compression="gzip")
    return len(df)


def fetch_cna_api(mp_id: str, sample_ids: list[str], entrez_map: dict[int, str], out_gz: Path) -> int:
    url = f"https://www.cbioportal.org/api/molecular-profiles/{mp_id}/discrete-copy-number/fetch?projection=SUMMARY"
    entrez_ids = sorted(entrez_map.keys())
    rows = []
    chunk = 1000
    for i in range(0, len(sample_ids), chunk):
        s_chunk = sample_ids[i:i + chunk]
        data = post_json(url, {"sampleIds": s_chunk, "entrezGeneIds": entrez_ids})
        for x in data:
            alt = int(x.get("alteration", 0))
            if alt in (-2, 2):  # keep high-level amplifications (+2) & homozygous deletions (-2)
                rows.append({
                    "SAMPLE_ID": x.get("sampleId", ""),
                    "PATIENT_ID": x.get("patientId", ""),
                    "HUGO_SYMBOL": entrez_map.get(int(x["entrezGeneId"]), str(x["entrezGeneId"])),
                    "CNA_ALTERATION": alt,
                })
    df = pd.DataFrame(rows, columns=["SAMPLE_ID", "PATIENT_ID", "HUGO_SYMBOL", "CNA_ALTERATION"])
    df.to_csv(out_gz, sep="\t", index=False, compression="gzip")
    return len(df)


def main():
    print("[study] Resolving Entrez Gene IDs for 40 breast cancer driver genes...")
    entrez_map = resolve_entrez_ids(KEY_GENES)
    print(f"  Resolved {len(entrez_map)} / {len(KEY_GENES)} genes.")

    supp_records = []

    # Register already-downloaded MSK-50K extra attrs & MSK-CHORD timelines
    dh = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public"
    pre_existing = [
        ("supplemental/msk_impact_50k_2026_breast_age_at_dx.tsv",
         "https://www.cbioportal.org/api/studies/msk_impact_50k_2026/clinical-data?clinicalDataType=PATIENT&attributeId=AGE_AT_DX",
         "MSK-50K Breast AGE_AT_DX"),
        ("supplemental/msk_impact_50k_2026_breast_facets_extra.tsv",
         "https://www.cbioportal.org/api/studies/msk_impact_50k_2026/clinical-data?clinicalDataType=SAMPLE",
         "MSK-50K Breast FACETS_PLOIDY/PURITY/QC/TMB/GENE_PANEL"),
        ("supplemental/msk_chord_2024_breast_timeline_diagnosis.tsv.gz",
         f"{dh}/msk_chord_2024/data_timeline_diagnosis.txt",
         "MSK-CHORD Breast data_timeline_diagnosis.txt"),
        ("supplemental/msk_chord_2024_breast_timeline_specimen.tsv.gz",
         f"{dh}/msk_chord_2024/data_timeline_specimen.txt",
         "MSK-CHORD Breast data_timeline_specimen.txt"),
        ("supplemental/msk_chord_2024_breast_timeline_progression.tsv.gz",
         f"{dh}/msk_chord_2024/data_timeline_progression.txt",
         "MSK-CHORD Breast data_timeline_progression.txt"),
        ("supplemental/msk_chord_2024_breast_timeline_performance_status.tsv.gz",
         f"{dh}/msk_chord_2024/data_timeline_performance_status.txt",
         "MSK-CHORD Breast data_timeline_performance_status.txt"),
    ]
    for rel, url, note in pre_existing:
        fp = RAW_DIR / rel
        assert fp.exists() and fp.stat().st_size > 0, f"Missing expected supplemental file {fp}"
        supp_records.append((rel, url, note))

    # Fetch mutations & CNAs via cBioPortal REST API for all 7 studies
    study_specs = [
        ("msk_chord_2024", "primary/msk_chord_2024_breast_clinical_sample.tsv",
         "msk_chord_2024_mutations", "msk_chord_2024_cna", []),
        ("brca_mbcproject_2022", "validation/brca_mbcproject_2022_clinical_sample.tsv",
         "brca_mbcproject_2022_mutations", "brca_mbcproject_2022_gistic", ["data_timeline_treatment.txt"]),
        ("brca_aurora_2023", "validation/brca_aurora_2023_clinical_sample.tsv",
         "brca_aurora_2023_mutations", None, ["data_timeline_followup.txt", "data_timeline_dx.txt"]),
        ("brca_metabric", "validation/brca_metabric_clinical_sample.tsv",
         "brca_metabric_mutations", "brca_metabric_cna", []),
        ("brca_tcga_pan_can_atlas_2018", "validation/brca_tcga_pan_can_atlas_2018_clinical_sample.tsv",
         "brca_tcga_pan_can_atlas_2018_mutations", "brca_tcga_pan_can_atlas_2018_gistic", ["data_genetic_ancestry.txt"]),
        ("brca_igr_2015", "validation/brca_igr_2015_clinical_sample.tsv",
         "brca_igr_2015_mutations", "brca_igr_2015_cna", []),
        ("brca_fuscc_2020", "validation/brca_fuscc_2020_clinical_sample.tsv",
         "brca_fuscc_2020_mutations", None, []),
    ]

    for study, sample_rel, mp_mut, mp_cna, extra_files in study_specs:
        sdf = pd.read_csv(RAW_DIR / sample_rel, sep="\t", comment="#", low_memory=False)
        sids = sorted(sdf["SAMPLE_ID"].dropna().astype(str).unique().tolist())
        if mp_mut:
            out_m = SUPP_DIR / f"{study}_mutations_keygenes.tsv.gz"
            n_m = fetch_mutations_api(mp_mut, sids, entrez_map, out_m)
            print(f"  [API] {study} mutations: {n_m} calls across {len(sids)} samples")
            supp_records.append((f"supplemental/{out_m.name}",
                                 f"https://www.cbioportal.org/api/molecular-profiles/{mp_mut}/mutations/fetch",
                                 f"{study} 40-gene somatic mutations ({n_m} calls)"))
        if mp_cna:
            out_c = SUPP_DIR / f"{study}_cna_keygenes.tsv.gz"
            n_c = fetch_cna_api(mp_cna, sids, entrez_map, out_c)
            print(f"  [API] {study} discrete CNA (±2): {n_c} calls across {len(sids)} samples")
            supp_records.append((f"supplemental/{out_c.name}",
                                 f"https://www.cbioportal.org/api/molecular-profiles/{mp_cna}/discrete-copy-number/fetch",
                                 f"{study} 40-gene high-level CNA ±2 ({n_c} calls)"))
        for ef in extra_files:
            u = f"{dh}/{study}/{ef}"
            out_e = SUPP_DIR / f"{study}_{ef.replace('data_', '').replace('.txt', '.tsv.gz')}"
            raw_b = get_bytes(u)
            with gzip.open(out_e, "wb") as fout:
                fout.write(raw_b)
            print(f"  [DH]  {study} {ef}: {len(raw_b)} bytes")
            supp_records.append((f"supplemental/{out_e.name}", u, f"{study} {ef}"))

    # Also fetch TCGA WGD/ploidy/FGA attributes via cBioPortal API (FRACTION_GENOME_ALTERED, ANEUPLOIDY_SCORE, etc.)
    tcga_s = pd.read_csv(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    tcga_sids = set(tcga_s["SAMPLE_ID"])
    url_fga = "https://www.cbioportal.org/api/studies/brca_tcga_pan_can_atlas_2018/clinical-data?clinicalDataType=SAMPLE&attributeId=FRACTION_GENOME_ALTERED&pageSize=10000"
    fga_data = json.loads(get_bytes(url_fga).decode("utf-8"))
    fga_rows = [{"SAMPLE_ID": x["sampleId"], "PATIENT_ID": x["patientId"], "FRACTION_GENOME_ALTERED": x.get("value")} for x in fga_data if x["sampleId"] in tcga_sids]
    out_fga = SUPP_DIR / "brca_tcga_pan_can_atlas_2018_fga.tsv"
    pd.DataFrame(fga_rows).to_csv(out_fga, sep="\t", index=False)
    print(f"  [API] TCGA FGA: {len(fga_rows)} samples")
    supp_records.append((f"supplemental/{out_fga.name}", url_fga, f"TCGA-BRCA FRACTION_GENOME_ALTERED ({len(fga_rows)} samples)"))

    # Also fetch MSK-CHORD FRACTION_GENOME_ALTERED via API for non-50K CHORD completeness check
    chord_s = pd.read_csv(RAW_DIR / "primary/msk_chord_2024_breast_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    chord_sids = set(chord_s["SAMPLE_ID"])
    url_cfga = "https://www.cbioportal.org/api/studies/msk_chord_2024/clinical-data?clinicalDataType=SAMPLE&attributeId=FRACTION_GENOME_ALTERED&pageSize=50000"
    cfga_data = json.loads(get_bytes(url_cfga).decode("utf-8"))
    cfga_rows = [{"SAMPLE_ID": x["sampleId"], "PATIENT_ID": x["patientId"], "FRACTION_GENOME_ALTERED": x.get("value")} for x in cfga_data if x["sampleId"] in chord_sids]
    out_cfga = SUPP_DIR / "msk_chord_2024_breast_fga.tsv"
    pd.DataFrame(cfga_rows).to_csv(out_cfga, sep="\t", index=False)
    print(f"  [API] MSK-CHORD FGA: {len(cfga_rows)} samples")
    supp_records.append((f"supplemental/{out_cfga.name}", url_cfga, f"MSK-CHORD Breast FRACTION_GENOME_ALTERED ({len(cfga_rows)} samples)"))

    # Write combined raw_data_sha256.json
    orig_manifest = json.loads((RAW_DIR / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    all_entries = []
    for item in orig_manifest["files"]:
        fp = RAW_DIR / item["relative_path"]
        actual_sha = sha256_file(fp)
        assert actual_sha == item["sha256"], f"Original SHA mismatch: {fp}"
        all_entries.append({
            "relative_path": item["relative_path"],
            "role": item["role"],
            "source_url": item["source_url"],
            "bytes": fp.stat().st_size,
            "sha256": actual_sha,
            "note": item["records_note"],
        })
    for rel, url, note in supp_records:
        fp = RAW_DIR / rel
        all_entries.append({
            "relative_path": rel,
            "role": "supplemental_public",
            "source_url": url,
            "bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
            "note": note,
        })

    payload = {
        "topic_id": "study",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "original_step0_files": len(orig_manifest["files"]),
        "supplemental_public_files": len(supp_records),
        "total_files": len(all_entries),
        "total_bytes": sum(x["bytes"] for x in all_entries),
        "files": all_entries,
    }
    out_sha = VERIF_DIR / "raw_data_sha256.json"
    out_sha.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (BASE_DIR / "_WORK/03_results/raw_data_sha256.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote raw_data_sha256.json ({len(all_entries)} files, {payload['total_bytes']/1e6:.2f} MB total).")


if __name__ == "__main__":
    main()
