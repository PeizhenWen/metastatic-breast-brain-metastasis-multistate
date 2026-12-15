#!/usr/bin/env python3
"""
Legacy cohort builder. The submitted analysis is 07_landmark_upgrade.py.
This script is retained so the earlier surveillance file can be rebuilt for audit.
Reads strictly from frozen _WORK/01_raw_data/ (43 SHA-256 verified files) and outputs clean,
analysis-ready analytical tables in _WORK/03_results/derived/:
  1. msk_chord_full_5368.csv         (Full MSK-CHORD Breast N=5,368 with eras, timelines, treatments, radiation, imaging, mutations/CNAs)
  2. msk_linked_4567.csv             (Exact 1:1 MSK-CHORD ∩ MSK-50K Breast N=4,567 with ANCESTRY_LABEL, FACETS_WGD, FGA, AGE_AT_DX)
  3. msk_m1_surveillance_lt.csv      (Left-truncated Canonical M1 CNS-free-at-entry surveillance cohort for competing-risk & DCA modeling)
  4. msk_multistate_long.csv         (Counting-process multi-state transition table: Bone-only -> Visceral -> CNS -> Death)
  5. msk_cns_era_cohort.csv          (All dated CNS metastasis patients in MSK-CHORD for T_CNS Post-CNS OS & time-varying therapy)
  6. msk_m1_era_cohort.csv           (All Canonical M1 patients in MSK-CHORD for lead-time-immune T_M1 OS & time-varying CNS interaction)
  7. cohort_flow_counts.json         (Exact integer flow counts for CONSORT/STROBE/TRIPOD+AI diagram)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
DERIVED_DIR = BASE_DIR / "_WORK/03_results/derived"
DERIVED_DIR.mkdir(parents=True, exist_ok=True)

CANON_M1_SITES = ["Bone", "Liver", "Lung", "Pleura", "Adrenal Glands", "Intra-Abdominal", "CNS/Brain"]
VISCERAL_SITES = ["Liver", "Lung", "Pleura", "Adrenal Glands", "Intra-Abdominal"]
DAYS_PER_MONTH = 30.4375


def build():
    # 1. Load primary MSK-CHORD & MSK-50K files
    cp = pd.read_csv(RAW_DIR / "primary/msk_chord_2024_breast_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    cs = pd.read_csv(RAW_DIR / "primary/msk_chord_2024_breast_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    ts = pd.read_csv(RAW_DIR / "primary/msk_chord_2024_breast_timeline_tumor_sites.tsv.gz", sep="\t", low_memory=False)
    tx = pd.read_csv(RAW_DIR / "primary/msk_chord_2024_breast_timeline_treatment.tsv.gz", sep="\t", low_memory=False)
    rt = pd.read_csv(RAW_DIR / "primary/msk_chord_2024_breast_timeline_radiation.tsv.gz", sep="\t", low_memory=False)
    p50 = pd.read_csv(RAW_DIR / "primary/msk_impact_50k_2026_breast_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    s50 = pd.read_csv(RAW_DIR / "primary/msk_impact_50k_2026_breast_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)

    age50 = pd.read_csv(RAW_DIR / "supplemental/msk_impact_50k_2026_breast_age_at_dx.tsv", sep="\t", low_memory=False)
    fac50 = pd.read_csv(RAW_DIR / "supplemental/msk_impact_50k_2026_breast_facets_extra.tsv", sep="\t", low_memory=False)
    cfga = pd.read_csv(RAW_DIR / "supplemental/msk_chord_2024_breast_fga.tsv", sep="\t", low_memory=False)
    tpg = pd.read_csv(RAW_DIR / "supplemental/msk_chord_2024_breast_timeline_progression.tsv.gz", sep="\t", low_memory=False)
    tdx = pd.read_csv(RAW_DIR / "supplemental/msk_chord_2024_breast_timeline_diagnosis.tsv.gz", sep="\t", low_memory=False)
    mut = pd.read_csv(RAW_DIR / "supplemental/msk_chord_2024_mutations_keygenes.tsv.gz", sep="\t", low_memory=False)
    cna = pd.read_csv(RAW_DIR / "supplemental/msk_chord_2024_cna_keygenes.tsv.gz", sep="\t", low_memory=False)

    assert len(cp) == 5368 and cp["PATIENT_ID"].nunique() == 5368
    assert len(p50) == 5803 and p50["PATIENT_ID"].nunique() == 5803

    # Merge CHORD patient + index sample + CHORD FGA
    full = cp.merge(cs, on="PATIENT_ID", how="left")
    full = full.merge(cfga[["SAMPLE_ID", "FRACTION_GENOME_ALTERED"]].rename(columns={"FRACTION_GENOME_ALTERED": "CHORD_FGA"}), on="SAMPLE_ID", how="left")
    full["CHORD_FGA"] = pd.to_numeric(full["CHORD_FGA"], errors="coerce")

    # Exact 1:1 linkage to MSK-50K
    overlap_ids = set(cp["PATIENT_ID"]) & set(p50["PATIENT_ID"])
    assert len(overlap_ids) == 4567

    age50["AGE_AT_DX_NUM"] = pd.to_numeric(age50["AGE_AT_DX"].astype(str).str.replace(">", "", regex=False).str.replace("<", "", regex=False), errors="coerce")
    full["IN_MSK50K"] = full["PATIENT_ID"].isin(overlap_ids).astype(int)
    full = full.merge(p50[["PATIENT_ID", "ANCESTRY_LABEL"]], on="PATIENT_ID", how="left")
    full = full.merge(age50[["PATIENT_ID", "AGE_AT_DX_NUM"]], on="PATIENT_ID", how="left")

    # Match MSK-50K FACETS strictly on index SAMPLE_ID first, fallback to earliest MSK-50K sample for the 40 linked pts with another sample ID
    s50m = s50.merge(fac50[["SAMPLE_ID", "FACETS_PLOIDY", "FACETS_PURITY", "FACETS_QC"]], on="SAMPLE_ID", how="left")
    exact_s = s50m[s50m["SAMPLE_ID"].isin(full["SAMPLE_ID"])].drop_duplicates("PATIENT_ID")
    fallback_s = s50m[s50m["PATIENT_ID"].isin(overlap_ids) & (~s50m["PATIENT_ID"].isin(exact_s["PATIENT_ID"]))].sort_values("SAMPLE_ID").drop_duplicates("PATIENT_ID")
    s50_best = pd.concat([exact_s, fallback_s], ignore_index=True)
    s50_best["WGD_EXACT_SAMPLE_MATCH"] = s50_best["SAMPLE_ID"].isin(full["SAMPLE_ID"]).astype(int)
    full = full.merge(
        s50_best[["PATIENT_ID", "FACETS_WGD", "FRACTION_GENOME_ALTERED", "FACETS_PLOIDY", "FACETS_PURITY", "FACETS_QC", "WGD_EXACT_SAMPLE_MATCH"]].rename(
            columns={"FRACTION_GENOME_ALTERED": "FGA_50K"}
        ),
        on="PATIENT_ID",
        how="left",
    )
    # Patient-level Ever-WGD (for sensitivity analysis & exact initial parity: 1,642 / 4,550)
    wgd_ever = s50m[s50m["PATIENT_ID"].isin(overlap_ids)].groupby("PATIENT_ID")["FACETS_WGD"].apply(
        lambda x: 1.0 if (x == True).any() else (0.0 if (x == False).any() else np.nan)
    ).rename("WGD_EVER")
    full = full.merge(wgd_ever, on="PATIENT_ID", how="left")
    full["FGA"] = pd.to_numeric(full["FGA_50K"], errors="coerce").combine_first(full["CHORD_FGA"])
    full["FACETS_PLOIDY"] = pd.to_numeric(full["FACETS_PLOIDY"], errors="coerce")
    full["FACETS_PURITY"] = pd.to_numeric(full["FACETS_PURITY"], errors="coerce")
    full["WGD_INDEX"] = full["FACETS_WGD"].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})

    # Receptor subtype & Era
    full["SUBTYPE"] = np.where(
        (full["HR"] == "Yes") & (full["HER2"] == "No"), "HR+/HER2-",
        np.where(
            (full["HR"] == "Yes") & (full["HER2"] == "Yes"), "HR+/HER2+",
            np.where((full["HR"] == "No") & (full["HER2"] == "Yes"), "HR-/HER2+", "TNBC"),
        ),
    )
    full["SUBTYPE_3"] = np.where(full["HER2"] == "Yes", "HER2+", np.where(full["HR"] == "Yes", "HR+/HER2-", "TNBC"))
    full["ERA"] = np.where(
        full["GENE_PANEL"].isin(["IMPACT341", "IMPACT410"]), "Early_2014_2017",
        np.where(full["GENE_PANEL"] == "IMPACT468", "Transition_2017_2020", "Modern_2021_2023"),
    )
    full["OS_EVENT"] = (full["OS_STATUS"] == "1:DECEASED").astype(int)
    full["OS_DAYS"] = full["OS_MONTHS"] * DAYS_PER_MONTH

    # Primary breast diagnosis timing (from data_timeline_diagnosis)
    tdx_prim = tdx.groupby("PATIENT_ID")["START_DATE"].min().rename("T_PRIMARY_DX_DAY")
    full = full.merge(tdx_prim, on="PATIENT_ID", how="left")

    # Age at sequencing (use AGE_AT_DX_NUM from MSK-50K when available; derive fallback from CURRENT_AGE_DEID - OS_MONTHS/12)
    full["AGE_AT_SEQ_EST"] = full["CURRENT_AGE_DEID"] - full["OS_MONTHS"] / 12.0
    full["AGE_PRIMARY"] = full["AGE_AT_DX_NUM"].combine_first(full["AGE_AT_SEQ_EST"])

    # Genetic ancestry clean 6-level grouping (pooling NAM n=7 & Unknown n=14 into ADMIX_OTHER for modeling stability while keeping raw ANCESTRY_LABEL!)
    full["ANCESTRY_MODEL"] = full["ANCESTRY_LABEL"].replace({"NAM": "ADMIX_OTHER", "Unknown": "ADMIX_OTHER"})

    # Somatic mutation & CNA flags on index sample
    mut_genes = ["TP53", "PIK3CA", "ERBB2", "ESR1", "GATA3", "CDH1", "PTEN", "BRCA1", "BRCA2", "NF1", "RB1", "MAP3K1", "KMT2C", "ARID1A", "AKT1", "KRAS", "FOXA1", "CBFB"]
    for g in mut_genes:
        s_set = set(mut.loc[mut["HUGO_SYMBOL"] == g, "SAMPLE_ID"])
        full[f"MUT_{g}"] = full["SAMPLE_ID"].isin(s_set).astype(int)
    amp_genes = ["ERBB2", "MYC", "CCND1", "FGFR1", "MDM2"]
    for g in amp_genes:
        s_set = set(cna.loc[(cna["HUGO_SYMBOL"] == g) & (cna["CNA_ALTERATION"] == 2), "SAMPLE_ID"])
        full[f"AMP_{g}"] = full["SAMPLE_ID"].isin(s_set).astype(int)
    del_genes = ["PTEN", "CDKN2A", "RB1"]
    for g in del_genes:
        s_set = set(cna.loc[(cna["HUGO_SYMBOL"] == g) & (cna["CNA_ALTERATION"] == -2), "SAMPLE_ID"])
        full[f"DEL_{g}"] = full["SAMPLE_ID"].isin(s_set).astype(int)

    # Tumor site earliest dates (days relative to sequencing day 0)
    first_site = ts.groupby(["PATIENT_ID", "TUMOR_SITE"])["START_DATE"].min().unstack()
    for col_name, site_lbl in [
        ("T_BONE", "Bone"), ("T_LIVER", "Liver"), ("T_LUNG", "Lung"), ("T_PLEURA", "Pleura"),
        ("T_ADRENAL", "Adrenal Glands"), ("T_INTRAAB", "Intra-Abdominal"), ("T_CNS", "CNS/Brain"),
    ]:
        full[col_name] = full["PATIENT_ID"].map(first_site[site_lbl]) if site_lbl in first_site.columns else np.nan

    t_m1 = ts[ts["TUMOR_SITE"].isin(CANON_M1_SITES)].groupby("PATIENT_ID")["START_DATE"].min().rename("T_M1")
    t_visc = ts[ts["TUMOR_SITE"].isin(VISCERAL_SITES)].groupby("PATIENT_ID")["START_DATE"].min().rename("T_VISC")
    full = full.merge(t_m1, on="PATIENT_ID", how="left").merge(t_visc, on="PATIENT_ID", how="left")

    # Treatment timelines (pre-seq agent count + CNS-penetrant agents first start day)
    tx_pre = tx[tx["START_DATE"] < 0].groupby("PATIENT_ID")["AGENT"].nunique().rename("N_AGENTS_PRE_SEQ")
    full = full.merge(tx_pre, on="PATIENT_ID", how="left")
    full["N_AGENTS_PRE_SEQ"] = full["N_AGENTS_PRE_SEQ"].fillna(0).astype(int)

    drug_groups = {
        "T_TUCATINIB": ["TUCATINIB"],
        "T_TDXD": ["FAM-TRASTUZUMAB DERUXTECAN"],
        "T_HER2_CNSPEN": ["TUCATINIB", "FAM-TRASTUZUMAB DERUXTECAN"],
        "T_SACITUZUMAB": ["SACITUZUMAB GOVITECAN"],
        "T_LAPATINIB": ["LAPATINIB"],
        "T_NERATINIB": ["NERATINIB"],
        "T_TDM1": ["ADO-TRASTUZUMAB EMTANSINE"],
        "T_CDK46": ["PALBOCICLIB", "RIBOCICLIB", "ABEMACICLIB", "LETROZOLE-RIBOCICLIB"],
    }
    for cname, agents in drug_groups.items():
        first_d = tx[tx["AGENT"].isin(agents)].groupby("PATIENT_ID")["START_DATE"].min()
        full[cname] = full["PATIENT_ID"].map(first_d)

    # Peri-CNS radiation (-14 to +180 days from T_CNS)
    rt_cns_m = rt.merge(full[["PATIENT_ID", "T_CNS"]].dropna(), on="PATIENT_ID", how="inner")
    rt_peri_pts = set(rt_cns_m[(rt_cns_m["START_DATE"] >= rt_cns_m["T_CNS"] - 14) & (rt_cns_m["START_DATE"] <= rt_cns_m["T_CNS"] + 180)]["PATIENT_ID"])
    full["RT_PERI_CNS"] = full["PATIENT_ID"].isin(rt_peri_pts).astype(int)

    # MRI imaging intensity per patient (from progression timeline & tumor_sites MR share)
    mr_prog = tpg.groupby("PATIENT_ID")["PROCEDURE_TYPE"].apply(lambda s: (s == "MR").sum()).rename("N_MR_SCANS")
    tot_prog = tpg.groupby("PATIENT_ID")["PROCEDURE_TYPE"].size().rename("N_TOTAL_SCANS")
    full = full.merge(mr_prog, on="PATIENT_ID", how="left").merge(tot_prog, on="PATIENT_ID", how="left")
    full["N_MR_SCANS"] = full["N_MR_SCANS"].fillna(0).astype(int)
    full["N_TOTAL_SCANS"] = full["N_TOTAL_SCANS"].fillna(0).astype(int)
    full["MR_SHARE"] = np.where(full["N_TOTAL_SCANS"] > 0, full["N_MR_SCANS"] / full["N_TOTAL_SCANS"], np.nan)

    # Save full MSK-CHORD (N=5,368) and exact linked MSK-CHORD ∩ MSK-50K (N=4,567)
    full.to_csv(DERIVED_DIR / "msk_chord_full_5368.csv", index=False)
    linked = full[full["IN_MSK50K"] == 1].copy()
    assert len(linked) == 4567
    linked.to_csv(DERIVED_DIR / "msk_linked_4567.csv", index=False)

    # 2. Build Aim 1 Left-Truncated Canonical M1 CNS Surveillance Cohort (from linked 4,567)
    m1_linked = linked[linked["T_M1"].notna()].copy()
    # Exclude patients who already had CNS at or before risk-set entry (t_cns <= max(t_m1, 0), or synchronous within 30d when t_m1 > 0)
    # Wait: let's be crystal clear and unified:
    # A patient enters the post-M1, post-sequencing surveillance risk set at t_entry_abs = max(T_M1, 0.0).
    # They are eligible for asymptomatic CNS surveillance if they are alive AND CNS-free at t_entry_abs (T_CNS is NA or T_CNS > t_entry_abs + 0).
    # Furthermore, to avoid counting synchronous M1-and-CNS diagnoses when M1 occurs after sequencing (T_M1 > 0), exclude synchronous CNS within <= 30d of T_M1!
    m1_linked["T_ENTRY_ABS"] = np.maximum(m1_linked["T_M1"], 0.0)
    has_cns_pre_entry = m1_linked["T_CNS"].notna() & ((m1_linked["T_CNS"] <= m1_linked["T_ENTRY_ABS"]) | ((m1_linked["T_M1"] > 0) & (m1_linked["T_CNS"] <= m1_linked["T_M1"] + 30)))
    surv_lt = m1_linked[~has_cns_pre_entry].copy()

    # Clocks relative to T_M1 (months)
    surv_lt["ENTRY_M"] = (surv_lt["T_ENTRY_ABS"] - surv_lt["T_M1"]) / DAYS_PER_MONTH
    surv_lt["CNS_M"] = (surv_lt["T_CNS"] - surv_lt["T_M1"]) / DAYS_PER_MONTH
    surv_lt["OS_M"] = (surv_lt["OS_DAYS"] - surv_lt["T_M1"]) / DAYS_PER_MONTH
    surv_lt["EXIT_M"] = np.where(surv_lt["T_CNS"].notna(), np.minimum(surv_lt["CNS_M"], surv_lt["OS_M"]), surv_lt["OS_M"])
    surv_lt["STATUS"] = np.where(
        surv_lt["T_CNS"].notna() & (surv_lt["T_CNS"] <= surv_lt["OS_DAYS"] + 1), 1,
        np.where(surv_lt["OS_EVENT"] == 1, 2, 0),
    )
    # Also prospective clock from T_ENTRY_ABS (months from surveillance entry = 0, used directly for MRI screening 12m/24m horizon!)
    surv_lt["TIME_FROM_ENTRY_M"] = surv_lt["EXIT_M"] - surv_lt["ENTRY_M"]
    surv_lt = surv_lt[surv_lt["TIME_FROM_ENTRY_M"] > 0.01].copy()

    # Baseline organ state strictly known at <= T_ENTRY_ABS (+14d radiology staging window around initial M1)
    win = surv_lt["T_ENTRY_ABS"] + 14.0
    surv_lt["BONE_ENTRY"] = (surv_lt["T_BONE"].notna() & (surv_lt["T_BONE"] <= win)).astype(int)
    surv_lt["LIVER_ENTRY"] = (surv_lt["T_LIVER"].notna() & (surv_lt["T_LIVER"] <= win)).astype(int)
    surv_lt["LUNG_ENTRY"] = (surv_lt["T_LUNG"].notna() & (surv_lt["T_LUNG"] <= win)).astype(int)
    surv_lt["PLEURA_ENTRY"] = (surv_lt["T_PLEURA"].notna() & (surv_lt["T_PLEURA"] <= win)).astype(int)
    surv_lt["VISC_ENTRY"] = (surv_lt["T_VISC"].notna() & (surv_lt["T_VISC"] <= win)).astype(int)
    surv_lt["N_ORGANS_ENTRY"] = (
        surv_lt["BONE_ENTRY"] + surv_lt["LIVER_ENTRY"] + surv_lt["LUNG_ENTRY"] + surv_lt["PLEURA_ENTRY"]
        + (surv_lt["T_ADRENAL"].notna() & (surv_lt["T_ADRENAL"] <= win)).astype(int)
        + (surv_lt["T_INTRAAB"].notna() & (surv_lt["T_INTRAAB"] <= win)).astype(int)
    )
    surv_lt["ORGAN_STATE_ENTRY"] = np.where(
        (surv_lt["VISC_ENTRY"] == 0) & (surv_lt["BONE_ENTRY"] == 1), "Bone_only",
        np.where(
            (surv_lt["LIVER_ENTRY"] == 1) & (surv_lt["LUNG_ENTRY"] == 1), "Liver_and_Lung",
            np.where(
                surv_lt["LUNG_ENTRY"] == 1, "Lung_visceral",
                np.where(surv_lt["LIVER_ENTRY"] == 1, "Liver_visceral", "Other_visceral"),
            ),
        ),
    )
    # Indicator of already M1 at sequencing (t_m1 <= 0) vs incident M1 post-sequencing (t_m1 > 0)
    surv_lt["M1_AT_SEQ"] = (surv_lt["T_M1"] <= 0).astype(int)
    surv_lt["PRIOR_MED_BIN"] = (surv_lt["PRIOR_MED_TO_MSK"] == "Prior medications to MSK").astype(int)
    surv_lt["NO_PRIOR_MED"] = (surv_lt["PRIOR_MED_TO_MSK"] == "No prior medications").astype(int)
    surv_lt.to_csv(DERIVED_DIR / "msk_m1_surveillance_lt.csv", index=False)

    # 3. Build 4-State Longitudinal Multi-State Counting-Process Table (Bone-only -> Visceral -> CNS -> Death)
    # Use ALL canonical M1 linked patients who enter post-sequencing risk set alive (os_days > 0)
    # States: 1 = Bone_only, 2 = Visceral, 3 = CNS, 4 = Death
    # Strictly left-truncated at t_entry = max(0, -T_M1)/30.4375 on the M1 clock!
    ms_rows = []
    for _, r in m1_linked.iterrows():
        t_m1_d = float(r["T_M1"])
        t_os_d = float(r["OS_DAYS"])
        if pd.isna(t_os_d) or t_os_d <= 0 or t_os_d <= t_m1_d + 1:
            continue
        t_entry_d = max(t_m1_d, 0.0)
        if t_os_d <= t_entry_d + 0.5:
            continue
        t_visc_d = float(r["T_VISC"]) if pd.notna(r["T_VISC"]) else np.inf
        t_cns_d = float(r["T_CNS"]) if pd.notna(r["T_CNS"]) else np.inf
        os_ev = int(r["OS_EVENT"])

        # Determine ordered state events occurring STRICTLY within (t_entry_d, t_os_d]
        # Current state at t_entry_d:
        if t_cns_d <= t_entry_d + 0.5:
            cur_state = "CNS"
        elif t_visc_d <= t_entry_d + 0.5:
            cur_state = "Visceral"
        else:
            cur_state = "Bone_only"

        # Future transitions strictly after t_entry_d and before t_os_d
        events = []
        if cur_state == "Bone_only":
            if t_visc_d > t_entry_d + 0.5 and t_visc_d < t_cns_d - 0.5 and t_visc_d < t_os_d - 0.5:
                events.append((t_visc_d, "Visceral"))
            if t_cns_d > t_entry_d + 0.5 and t_cns_d < t_os_d - 0.5:
                events.append((t_cns_d, "CNS"))
        elif cur_state == "Visceral":
            if t_cns_d > t_entry_d + 0.5 and t_cns_d < t_os_d - 0.5:
                events.append((t_cns_d, "CNS"))

        events.sort(key=lambda x: x[0])
        base_meta = {
            "PATIENT_ID": r["PATIENT_ID"],
            "SUBTYPE": r["SUBTYPE"],
            "SUBTYPE_3": r["SUBTYPE_3"],
            "ANCESTRY_MODEL": r["ANCESTRY_MODEL"],
            "WGD_INDEX": r["WGD_INDEX"],
            "FGA": r["FGA"],
            "AGE_PRIMARY": r["AGE_PRIMARY"],
            "MUT_TP53": r["MUT_TP53"],
            "MUT_GATA3": r["MUT_GATA3"],
            "ERA": r["ERA"],
            "INIT_STATE_AT_ENTRY": cur_state,
        }
        cur_t = t_entry_d
        for ev_t, next_s in events:
            if ev_t > cur_t + 0.1:
                ms_rows.append({
                    **base_meta,
                    "tstart": (cur_t - t_m1_d) / DAYS_PER_MONTH,
                    "tstop": (ev_t - t_m1_d) / DAYS_PER_MONTH,
                    "tstart_entry": (cur_t - t_entry_d) / DAYS_PER_MONTH,
                    "tstop_entry": (ev_t - t_entry_d) / DAYS_PER_MONTH,
                    "from_state": cur_state,
                    "to_state": next_s,
                })
                cur_t = ev_t
                cur_state = next_s
        # Final interval to Death or Censor
        if t_os_d > cur_t + 0.1:
            ms_rows.append({
                **base_meta,
                "tstart": (cur_t - t_m1_d) / DAYS_PER_MONTH,
                "tstop": (t_os_d - t_m1_d) / DAYS_PER_MONTH,
                "tstart_entry": (cur_t - t_entry_d) / DAYS_PER_MONTH,
                "tstop_entry": (t_os_d - t_entry_d) / DAYS_PER_MONTH,
                "from_state": cur_state,
                "to_state": "Death" if os_ev == 1 else "Censor",
            })
    ms_df = pd.DataFrame(ms_rows)
    ms_df.to_csv(DERIVED_DIR / "msk_multistate_long.csv", index=False)

    # 4. Build Aim 2 Era Cohorts from Full MSK-CHORD Breast (N=5,368)
    # 4A: All dated CNS metastasis patients (T_CNS clock, left-truncated at max(0, -T_CNS))
    cns_era = full[full["T_CNS"].notna()].copy()
    cns_era["ENTRY_M"] = np.maximum(0.0, -cns_era["T_CNS"]) / DAYS_PER_MONTH
    cns_era["EXIT_M"] = (cns_era["OS_DAYS"] - cns_era["T_CNS"]) / DAYS_PER_MONTH
    cns_era = cns_era[cns_era["EXIT_M"] > cns_era["ENTRY_M"] + 0.01].copy()
    cns_era["VISC_AT_CNS"] = (cns_era["T_VISC"].notna() & (cns_era["T_VISC"] <= cns_era["T_CNS"] + 30)).astype(int)
    cns_era["BONE_AT_CNS"] = (cns_era["T_BONE"].notna() & (cns_era["T_BONE"] <= cns_era["T_CNS"] + 30)).astype(int)
    cns_era["LIVER_AT_CNS"] = (cns_era["T_LIVER"].notna() & (cns_era["T_LIVER"] <= cns_era["T_CNS"] + 30)).astype(int)
    cns_era["LUNG_AT_CNS"] = (cns_era["T_LUNG"].notna() & (cns_era["T_LUNG"] <= cns_era["T_CNS"] + 30)).astype(int)
    cns_era["PRIOR_MED_BIN"] = (cns_era["PRIOR_MED_TO_MSK"] == "Prior medications to MSK").astype(int)
    cns_era["MET_SAMPLE"] = (cns_era["SAMPLE_TYPE"] == "Metastasis").astype(int)
    cns_era["CNS_POST_SEQ"] = (cns_era["T_CNS"] > 0).astype(int)
    cns_era["M1_TO_CNS_M"] = np.maximum(0.0, (cns_era["T_CNS"] - cns_era["T_M1"]) / DAYS_PER_MONTH)
    cns_era.to_csv(DERIVED_DIR / "msk_cns_era_cohort.csv", index=False)

    # 4B: All Canonical M1 patients in MSK-CHORD (lead-time-immune T_M1 clock!)
    m1_era = full[full["T_M1"].notna()].copy()
    m1_era["ENTRY_M"] = np.maximum(0.0, -m1_era["T_M1"]) / DAYS_PER_MONTH
    m1_era["EXIT_M"] = (m1_era["OS_DAYS"] - m1_era["T_M1"]) / DAYS_PER_MONTH
    m1_era = m1_era[m1_era["EXIT_M"] > m1_era["ENTRY_M"] + 0.01].copy()
    m1_era["CNS_OFFSET_M"] = (m1_era["T_CNS"] - m1_era["T_M1"]) / DAYS_PER_MONTH
    m1_era["VISC_AT_M1"] = (m1_era["T_VISC"].notna() & (m1_era["T_VISC"] <= np.maximum(m1_era["T_M1"], 0.0) + 14)).astype(int)
    m1_era["PRIOR_MED_BIN"] = (m1_era["PRIOR_MED_TO_MSK"] == "Prior medications to MSK").astype(int)
    m1_era["MET_SAMPLE"] = (m1_era["SAMPLE_TYPE"] == "Metastasis").astype(int)
    m1_era.to_csv(DERIVED_DIR / "msk_m1_era_cohort.csv", index=False)

    # 5. Record exact integer flow counts
    flow = {
        "msk_chord_breast_total": int(len(full)),
        "msk_chord_cns_ever_patient_flag": int((full["CNS_BRAIN"] == "Yes").sum()),
        "msk_chord_cns_dated_timeline": int(full["T_CNS"].notna().sum()),
        "msk_chord_os_deaths": int(full["OS_EVENT"].sum()),
        "msk_50k_breast_total": int(len(p50)),
        "exact_1to1_linked_patients": int(len(linked)),
        "linked_exact_sample_id_matches": int((linked["WGD_EXACT_SAMPLE_MATCH"] == 1).sum()),
        "linked_wgd_index_evaluable": int(linked["WGD_INDEX"].notna().sum()),
        "linked_wgd_index_positive": int((linked["WGD_INDEX"] == 1).sum()),
        "linked_wgd_ever_evaluable": int(linked["WGD_EVER"].notna().sum()),
        "linked_wgd_ever_positive": int((linked["WGD_EVER"] == 1).sum()),
        "linked_facets_qc_pass": int((linked["FACETS_QC"] == "Pass").sum()),
        "linked_canonical_m1_total": int(len(m1_linked)),
        "linked_m1_pre_entry_or_sync_cns_excluded": int(has_cns_pre_entry.sum()),
        "linked_m1_surveillance_cohort": int(len(surv_lt)),
        "linked_m1_surveillance_cns_events": int((surv_lt["STATUS"] == 1).sum()),
        "linked_m1_surveillance_competing_deaths": int((surv_lt["STATUS"] == 2).sum()),
        "linked_m1_surveillance_censored": int((surv_lt["STATUS"] == 0).sum()),
        "linked_m1_surveillance_m1_at_seq": int((surv_lt["M1_AT_SEQ"] == 1).sum()),
        "linked_m1_surveillance_incident_m1": int((surv_lt["M1_AT_SEQ"] == 0).sum()),
        "multistate_intervals": int(len(ms_df)),
        "multistate_unique_patients": int(ms_df["PATIENT_ID"].nunique()),
        "era_cns_dated_cohort_n": int(len(cns_era)),
        "era_cns_dated_deaths": int(cns_era["OS_EVENT"].sum()),
        "era_m1_full_cohort_n": int(len(m1_era)),
        "era_m1_full_deaths": int(m1_era["OS_EVENT"].sum()),
        "external_6_cohorts_total_patients": 4234,
        "grand_total_unique_patients_discovery_plus_external": int(len(full) + 4234),
        "grand_total_linked_plus_external": int(len(linked) + 4234),
    }
    (DERIVED_DIR / "cohort_flow_counts.json").write_text(json.dumps(flow, indent=2), encoding="utf-8")
    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    build()
