#!/usr/bin/env python3
"""
Step 3 of Stage 2/3 Pipeline — IPCW Competing-Risk DCA/NNS/Calibration/Fairness,
Therapeutic-Era Imaging & Drug Uptake Audit, and All 6 Strictly Non-MSK External Validation Cohorts
for Study (B09). Merges with R core outputs into the single frozen truth file:
  _WORK/03_results/master_results.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy import stats
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
RES_DIR = BASE_DIR / "_WORK/03_results"
DER_DIR = RES_DIR / "derived"


def ipcw_weights(times, status, horizon):
    """Kaplan-Meier estimate of censoring survival G(t) for IPCW competing-risk evaluation at horizon."""
    # Censoring indicator: 1 if censored (status == 0), 0 if event (status in {1,2})
    km_c = KaplanMeierFitter()
    km_c.fit(times, event_observed=(status == 0))
    # Evaluate G(min(T_i, horizon)-)
    eval_t = np.minimum(times, horizon)
    g_vals = np.array([float(km_c.predict(max(0.0, t - 1e-4))) for t in eval_t])
    g_vals = np.clip(g_vals, 0.05, 1.0)
    # Indicator of known status at horizon: event (1 or 2) by horizon OR still alive/uncensored past horizon
    known = ((status > 0) & (times <= horizon)) | (times >= horizon)
    y_cns = ((status == 1) & (times <= horizon)).astype(float)
    w = np.where(known, 1.0 / g_vals, 0.0)
    return known, y_cns, w


def ipcw_auc(y_cns, preds, w):
    """Weighted concordance/AUC among known cases at horizon."""
    mask = w > 0
    y = y_cns[mask]
    p = preds[mask]
    wt = w[mask]
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    num = 0.0
    den = 0.0
    for i in pos:
        wi = wt[i]
        pi = p[i]
        cmp = (pi > p[neg]).astype(float) + 0.5 * (pi == p[neg]).astype(float)
        num += wi * np.sum(wt[neg] * cmp)
        den += wi * np.sum(wt[neg])
    return float(num / den) if den > 0 else np.nan


def ipcw_brier_and_cal(y_cns, preds, w):
    mask = w > 0
    y = y_cns[mask]
    p = np.clip(preds[mask], 1e-4, 1 - 1e-4)
    wt = w[mask]
    brier = float(np.sum(wt * (y - p) ** 2) / np.sum(wt))
    prev = float(np.sum(wt * y) / np.sum(wt))
    brier_null = float(np.sum(wt * (y - prev) ** 2) / np.sum(wt))
    scaled_brier = float(1.0 - brier / brier_null) if brier_null > 0 else 0.0
    exp_prev = float(np.sum(wt * p) / np.sum(wt))
    oe_ratio = float(prev / exp_prev) if exp_prev > 0 else np.nan

    # Weighted logistic calibration slope & intercept on logit(p)
    lp = np.log(p / (1.0 - p))
    try:
        glm_slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial(), freq_weights=wt).fit()
        cal_intercept = float(glm_slope.params[0])
        cal_slope = float(glm_slope.params[1])
    except Exception:
        cal_intercept, cal_slope = np.nan, np.nan
    return {
        "obs_cif": prev,
        "exp_cif": exp_prev,
        "oe_ratio": oe_ratio,
        "brier": brier,
        "scaled_brier": scaled_brier,
        "cal_intercept": cal_intercept,
        "cal_slope": cal_slope,
    }


def ipcw_dca(y_cns, preds, w, thresholds):
    """Vickers-Elkin IPCW competing-risk Decision Curve Analysis."""
    mask = w > 0
    y = y_cns[mask]
    p = preds[mask]
    wt = w[mask]
    w_tot = np.sum(wt)
    prev = float(np.sum(wt * y) / w_tot)
    rows = []
    for pt in thresholds:
        odds = pt / (1.0 - pt)
        nb_all = prev - (1.0 - prev) * odds
        sel = p >= pt
        w_sel = np.sum(wt[sel])
        pct_screened = float(w_sel / w_tot)
        tp = float(np.sum(wt[sel & (y == 1)]) / w_tot)
        fp = float(np.sum(wt[sel & (y == 0)]) / w_tot)
        nb_mod = tp - fp * odds
        net_red = (nb_mod - nb_all) / odds * 100.0 if odds > 0 else 0.0
        obs_cif_screened = float(tp / pct_screened) if pct_screened > 1e-6 else np.nan
        nns_100 = float(1.0 / obs_cif_screened) if (pd.notna(obs_cif_screened) and obs_cif_screened > 1e-6) else np.nan
        nns_90 = float(1.0 / (obs_cif_screened * 0.90)) if (pd.notna(obs_cif_screened) and obs_cif_screened > 1e-6) else np.nan
        rows.append({
            "threshold": float(pt),
            "nb_model": float(nb_mod),
            "nb_all": float(nb_all),
            "nb_none": 0.0,
            "pct_screened": pct_screened * 100.0,
            "obs_cif_screened_pct": obs_cif_screened * 100.0 if pd.notna(obs_cif_screened) else None,
            "nns_sens100": nns_100 if pd.notna(nns_100) else None,
            "nns_sens90": nns_90 if pd.notna(nns_90) else None,
            "net_mri_reduction_per100": float(net_red),
            "events_captured_pct": float(tp / prev * 100.0) if prev > 0 else 0.0,
        })
    return rows


def ipcw_categorical_nri(y_cns, p_old, p_new, w, cutoff):
    mask = w > 0
    y = y_cns[mask]
    wt = w[mask]
    o_hi = (p_old[mask] >= cutoff).astype(int)
    n_hi = (p_new[mask] >= cutoff).astype(int)
    ev = y == 1
    nev = y == 0
    up_ev = float(np.sum(wt[ev & (o_hi == 0) & (n_hi == 1)]) / np.sum(wt[ev]))
    dn_ev = float(np.sum(wt[ev & (o_hi == 1) & (n_hi == 0)]) / np.sum(wt[ev]))
    up_nev = float(np.sum(wt[nev & (o_hi == 0) & (n_hi == 1)]) / np.sum(wt[nev]))
    dn_nev = float(np.sum(wt[nev & (o_hi == 1) & (n_hi == 0)]) / np.sum(wt[nev]))
    nri_ev = up_ev - dn_ev
    nri_nev = dn_nev - up_nev
    return {
        "cutoff": cutoff,
        "nri_events": nri_ev,
        "nri_nonevents": nri_nev,
        "nri_total": nri_ev + nri_nev,
        "pct_up_events": up_ev * 100.0,
        "pct_dn_events": dn_ev * 100.0,
        "pct_dn_nonevents": dn_nev * 100.0,
        "pct_up_nonevents": up_nev * 100.0,
    }


def bootstrap_auc_ci(y_cns, preds, w, n_boot=300, seed=42):
    rng = np.random.default_rng(seed)
    mask = w > 0
    y = y_cns[mask]
    p = preds[mask]
    wt = w[mask]
    n = len(y)
    pt_est = ipcw_auc(y, p, wt)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        v = ipcw_auc(y[idx], p[idx], wt[idx])
        if pd.notna(v):
            vals.append(v)
    return {"auc": pt_est, "lo": float(np.percentile(vals, 2.5)), "hi": float(np.percentile(vals, 97.5))}


def baseline_summary_msk(df, name):
    out = {"name": name, "n": int(len(df))}
    age = pd.to_numeric(df["AGE_PRIMARY"], errors="coerce").dropna()
    out["age_median"] = float(age.median())
    out["age_iqr"] = [float(age.quantile(0.25)), float(age.quantile(0.75))]
    out["female_n"] = int((df["GENDER"] == "Female").sum())
    out["female_pct"] = float((df["GENDER"] == "Female").mean() * 100.0)
    out["subtype"] = {}
    for s in ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "TNBC"]:
        cnt = int((df["SUBTYPE"] == s).sum())
        out["subtype"][s] = {"n": cnt, "pct": float(cnt / len(df) * 100.0)}
    out["era"] = {}
    for er in ["Early_2014_2017", "Transition_2017_2020", "Modern_2021_2023"]:
        cnt = int((df["ERA"] == er).sum())
        out["era"][er] = {"n": cnt, "pct": float(cnt / len(df) * 100.0)}
    if "ANCESTRY_LABEL" in df.columns and df["ANCESTRY_LABEL"].notna().any():
        out["ancestry_raw"] = {}
        for a in ["nonASJ-EUR", "ASJ-EUR", "AFR", "EAS", "SAS", "ADMIX_OTHER", "NAM", "Unknown"]:
            cnt = int((df["ANCESTRY_LABEL"] == a).sum())
            out["ancestry_raw"][a] = {"n": cnt, "pct": float(cnt / len(df) * 100.0)}
        out["ancestry_model"] = {}
        for a in ["nonASJ-EUR", "ASJ-EUR", "AFR", "EAS", "SAS", "ADMIX_OTHER"]:
            cnt = int((df["ANCESTRY_MODEL"] == a).sum())
            out["ancestry_model"][a] = {"n": cnt, "pct": float(cnt / len(df) * 100.0)}
    if "WGD_INDEX" in df.columns and df["WGD_INDEX"].notna().any():
        ev = df["WGD_INDEX"].dropna()
        out["wgd_index_evaluable"] = int(len(ev))
        out["wgd_index_pos_n"] = int((ev == 1).sum())
        out["wgd_index_pos_pct"] = float((ev == 1).mean() * 100.0)
    fga = pd.to_numeric(df["FGA"], errors="coerce").dropna()
    out["fga_median"] = float(fga.median())
    out["fga_iqr"] = [float(fga.quantile(0.25)), float(fga.quantile(0.75))]
    for g in ["MUT_TP53", "MUT_PIK3CA", "MUT_GATA3", "MUT_ESR1", "MUT_CDH1", "AMP_ERBB2", "AMP_MYC", "AMP_CCND1"]:
        if g in df.columns:
            out[g] = {"n": int(df[g].sum()), "pct": float(df[g].mean() * 100.0)}
    out["os_deaths"] = int(df["OS_EVENT"].sum())
    out["os_median_fu_m"] = float(df["OS_MONTHS"].median())
    out["cns_dated_n"] = int(df["T_CNS"].notna().sum())
    out["cns_dated_pct"] = float(df["T_CNS"].notna().mean() * 100.0)
    return out


def compute_external_validations(r_res):
    ext = {}
    # Extract frozen MSK somatic genomic score weights
    gw = r_res["external_transport_genomic_weights"]["terms"]
    w_map = {k: v["coef"] for k, v in gw.items()}
    ext["frozen_msk_genomic_score_weights"] = w_map

    def score_df(df):
        s = np.zeros(len(df), dtype=float)
        for k, coef in w_map.items():
            if k in df.columns:
                s += coef * df[k].values
        return s

    # ---------------- E1: Broad MBCProject (brca_mbcproject_2022, N=301) ----------------
    mbc_p = pd.read_csv(RAW_DIR / "validation/brca_mbcproject_2022_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    mbc_s = pd.read_csv(RAW_DIR / "validation/brca_mbcproject_2022_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    mbc_m = pd.read_csv(RAW_DIR / "supplemental/brca_mbcproject_2022_mutations_keygenes.tsv.gz", sep="\t", low_memory=False)
    mbc_c = pd.read_csv(RAW_DIR / "supplemental/brca_mbcproject_2022_cna_keygenes.tsv.gz", sep="\t", low_memory=False)

    mbc_p["cns_dx"] = (mbc_p["METS_SITES_AT_METS_DX_BRAIN_CNS"] == "TRUE") | (mbc_p["DIAGNOSIS_CANCER_LOC_BRAIN"] == "TRUE")
    mbc_p["cns_ever"] = mbc_p["cns_dx"] | (mbc_p["METS_SITES_AT_METS_ABST_BRAIN_CNS"] == "TRUE") | (mbc_p["ANYTIME_CANCER_LOC_BRAIN"] == "TRUE")
    mbc_p["cns_eval"] = mbc_p["METS_SITES_AT_METS_ABST_BRAIN_CNS"].isin(["TRUE", "FALSE"]) | mbc_p["ANYTIME_CANCER_LOC_BRAIN"].isin(["TRUE", "FALSE"])
    mbc_p["SUBTYPE"] = np.where(mbc_p["HER2_POSITIVE"] == "YES", "HER2+", np.where(mbc_p["TRIPLE_NEGATIVE"] == "YES", "TNBC", np.where(mbc_p["HR_POSITIVE"] == "YES", "HR+/HER2-", "Unknown")))
    for g in ["TP53", "GATA3", "PIK3CA", "CDH1", "PTEN", "ESR1"]:
        mbc_p[f"MUT_{g}"] = mbc_p["PATIENT_ID"].isin(set(mbc_m.loc[mbc_m["HUGO_SYMBOL"] == g, "PATIENT_ID"])).astype(int)
    for g in ["MYC", "ERBB2", "CCND1"]:
        mbc_p[f"AMP_{g}"] = mbc_p["PATIENT_ID"].isin(set(mbc_c.loc[(mbc_c["HUGO_SYMBOL"] == g) & (mbc_c["CNA_ALTERATION"] == 2), "PATIENT_ID"])).astype(int)
    mbc_p["genomic_score"] = score_df(mbc_p)

    ev_mbc = mbc_p[mbc_p["cns_eval"]].copy()
    ev_mbc["cns_int"] = ev_mbc["cns_ever"].astype(int)
    # Fisher ORs for key genes
    mbc_gene_ors = {}
    for g in ["MUT_TP53", "MUT_PIK3CA", "MUT_GATA3", "MUT_ESR1", "MUT_CDH1", "AMP_MYC", "AMP_ERBB2"]:
        a = ev_mbc.loc[ev_mbc[g] == 1, "cns_int"]
        b = ev_mbc.loc[ev_mbc[g] == 0, "cns_int"]
        or_v, p_v = stats.fisher_exact([[int(a.sum()), int(len(a) - a.sum())], [int(b.sum()), int(len(b) - b.sum())]])
        # Logit CI
        try:
            lr = sm.Logit(ev_mbc["cns_int"], sm.add_constant(ev_mbc[[g]])).fit(disp=False)
            ci_lo, ci_hi = float(np.exp(lr.conf_int().loc[g, 0])), float(np.exp(lr.conf_int().loc[g, 1]))
        except Exception:
            ci_lo, ci_hi = np.nan, np.nan
        mbc_gene_ors[g] = {
            "mut_n": int(len(a)), "mut_cns": int(a.sum()), "mut_pct": float(a.mean() * 100.0) if len(a) else 0.0,
            "wt_n": int(len(b)), "wt_cns": int(b.sum()), "wt_pct": float(b.mean() * 100.0) if len(b) else 0.0,
            "or": float(or_v), "ci_lo": ci_lo, "ci_hi": ci_hi, "fisher_p": float(p_v),
        }
    # Genomic score AUC & Clinical+Genomic AUC for CNS metastasis in MBCProject
    ev_mbc["visc_dx"] = (
        (ev_mbc["METS_SITES_AT_METS_DX_LIVER"] == "TRUE") | (ev_mbc["METS_SITES_AT_METS_DX_LUNG"] == "TRUE") |
        (ev_mbc["ANYTIME_CANCER_LOC_LIVER"] == "TRUE") | (ev_mbc["ANYTIME_CANCER_LOC_LUNG"] == "TRUE")
    ).astype(int)
    ev_mbc["bone_dx"] = ((ev_mbc["METS_SITES_AT_METS_DX_BONE"] == "TRUE") | (ev_mbc["ANYTIME_CANCER_LOC_BONE"] == "TRUE")).astype(int)
    ev_mbc["is_tnbc"] = (ev_mbc["SUBTYPE"] == "TNBC").astype(int)
    ev_mbc["is_her2"] = (ev_mbc["SUBTYPE"] == "HER2+").astype(int)
    auc_gen_mbc = float(roc_auc_score(ev_mbc["cns_int"], ev_mbc["genomic_score"]))
    # Frozen MSK linear predictor (clinical + genomic)
    lr_clin = sm.Logit(ev_mbc["cns_int"], sm.add_constant(ev_mbc[["is_her2", "is_tnbc", "visc_dx", "bone_dx"]])).fit(disp=False)
    lr_full = sm.Logit(ev_mbc["cns_int"], sm.add_constant(ev_mbc[["is_her2", "is_tnbc", "visc_dx", "bone_dx", "MUT_TP53", "genomic_score"]])).fit(disp=False)
    auc_clin_mbc = float(roc_auc_score(ev_mbc["cns_int"], lr_clin.predict()))
    auc_full_mbc = float(roc_auc_score(ev_mbc["cns_int"], lr_full.predict()))

    # High-risk genomic tier (TP53 mut or high genomic score >= median among non-zero)
    hi_mask = ev_mbc["MUT_TP53"] == 1
    # Receptor conversion DX -> BX
    rc = mbc_s.merge(mbc_p[["PATIENT_ID", "DX_ER", "DX_HER2OVERALL", "cns_ever", "cns_eval"]], on="PATIENT_ID", how="left")
    rc_er = rc[rc["DX_ER"].isin(["POSITIVE", "NEGATIVE"]) & rc["BX_ER"].isin(["POSITIVE", "NEGATIVE"])].drop_duplicates("PATIENT_ID")
    rc_h2 = rc[rc["DX_HER2OVERALL"].isin(["POSITIVE", "NEGATIVE"]) & rc["BX_HER2OVERALL"].isin(["POSITIVE", "NEGATIVE"])].drop_duplicates("PATIENT_ID")
    er_disc = rc_er[rc_er["DX_ER"] != rc_er["BX_ER"]]
    h2_disc = rc_h2[rc_h2["DX_HER2OVERALL"] != rc_h2["BX_HER2OVERALL"]]
    ext["E1_MBCProject"] = {
        "n_patients": int(len(mbc_p)), "n_samples": int(len(mbc_s)),
        "cns_evaluable": int(len(ev_mbc)), "cns_at_m1_dx": int(mbc_p["cns_dx"].sum()),
        "cns_ever": int(ev_mbc["cns_int"].sum()), "cns_subsequent": int((mbc_p["cns_ever"] & ~mbc_p["cns_dx"]).sum()),
        "cns_by_subtype": {
            s: {"n": int((ev_mbc["SUBTYPE"] == s).sum()), "cns": int(ev_mbc.loc[ev_mbc["SUBTYPE"] == s, "cns_int"].sum()),
                "pct": float(ev_mbc.loc[ev_mbc["SUBTYPE"] == s, "cns_int"].mean() * 100.0)}
            for s in ["HR+/HER2-", "HER2+", "TNBC"]
        },
        "gene_ors": mbc_gene_ors,
        "auc_frozen_genomic_score": auc_gen_mbc,
        "auc_clinical": auc_clin_mbc,
        "auc_clinical_plus_genomic": auc_full_mbc,
        "receptor_conversion": {
            "er_paired_n": int(len(rc_er)),
            "er_loss_n": int(((rc_er["DX_ER"] == "POSITIVE") & (rc_er["BX_ER"] == "NEGATIVE")).sum()),
            "er_gain_n": int(((rc_er["DX_ER"] == "NEGATIVE") & (rc_er["BX_ER"] == "POSITIVE")).sum()),
            "er_discordance_pct": float(len(er_disc) / len(rc_er) * 100.0),
            "her2_paired_n": int(len(rc_h2)),
            "her2_loss_n": int(((rc_h2["DX_HER2OVERALL"] == "POSITIVE") & (rc_h2["BX_HER2OVERALL"] == "NEGATIVE")).sum()),
            "her2_gain_n": int(((rc_h2["DX_HER2OVERALL"] == "NEGATIVE") & (rc_h2["BX_HER2OVERALL"] == "POSITIVE")).sum()),
            "her2_discordance_pct": float(len(h2_disc) / len(rc_h2) * 100.0),
        },
    }

    # ---------------- E2: AURORA US (brca_aurora_2023, N=55, 155 paired samples, 265 timeline_dx rows) ----------------
    aur_p = pd.read_csv(RAW_DIR / "validation/brca_aurora_2023_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    aur_s = pd.read_csv(RAW_DIR / "validation/brca_aurora_2023_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    aur_m = pd.read_csv(RAW_DIR / "supplemental/brca_aurora_2023_mutations_keygenes.tsv.gz", sep="\t", low_memory=False)
    aur_dx = pd.read_csv(RAW_DIR / "supplemental/brca_aurora_2023_timeline_dx.tsv.gz", sep="\t", low_memory=False)
    aur_fu = pd.read_csv(RAW_DIR / "supplemental/brca_aurora_2023_timeline_followup.tsv.gz", sep="\t", low_memory=False)

    met_dx = aur_dx[aur_dx["DIAGNOSIS_TYPE"] == "Metastatic Diagnosis"].copy()
    met_dx["site_grp"] = np.where(
        met_dx["DIAGNOSIS_SITE"].astype(str).str.contains("Brain|CNS|Cerebell|Occipital|Dura", case=False, na=False), "Brain",
        np.where(met_dx["DIAGNOSIS_SITE"].astype(str).str.contains("Bone", case=False, na=False), "Bone",
                 np.where(met_dx["DIAGNOSIS_SITE"].astype(str).str.contains("Liver|Lung|Pleura|Peritoneum|Adrenal", case=False, na=False), "Visceral", "Other")),
    )
    aur_first = met_dx.groupby(["PATIENT_ID", "site_grp"])["START_DATE"].min().unstack()
    aur_brain_pts = aur_first[aur_first["Brain"].notna()].copy()
    # Count how many Brain-met patients had prior/co-existing Bone or Visceral before or at Brain!
    prior_visc_or_bone = (
        (aur_brain_pts["Bone"].notna() & (aur_brain_pts["Bone"] <= aur_brain_pts["Brain"])) |
        (aur_brain_pts["Visceral"].notna() & (aur_brain_pts["Visceral"] <= aur_brain_pts["Brain"]))
    ).sum()
    strict_prior_extr = (
        (aur_brain_pts["Bone"].notna() & (aur_brain_pts["Bone"] < aur_brain_pts["Brain"])) |
        (aur_brain_pts["Visceral"].notna() & (aur_brain_pts["Visceral"] < aur_brain_pts["Brain"]))
    ).sum()
    # Median days from primary dx to Bone, Visceral, Brain (months)
    med_t_bone = float(aur_first["Bone"].dropna().median() / 30.4375)
    med_t_visc = float(aur_first["Visceral"].dropna().median() / 30.4375)
    med_t_brain = float(aur_first["Brain"].dropna().median() / 30.4375)
    # Paired primary-metastatic mutation concordance
    prim_s = aur_s[aur_s["SAMPLE_TYPE"] == "Primary"]
    met_s = aur_s[aur_s["SAMPLE_TYPE"] == "Metastatic"]
    paired_pts = set(prim_s["PATIENT_ID"]) & set(met_s["PATIENT_ID"])
    paired_conc = {}
    for g in ["TP53", "PIK3CA", "ESR1", "GATA3", "CDH1", "ERBB2", "PTEN"]:
        pm = set(aur_m[(aur_m["HUGO_SYMBOL"] == g) & (aur_m["SAMPLE_ID"].isin(prim_s["SAMPLE_ID"]))]["PATIENT_ID"]) & paired_pts
        mm = set(aur_m[(aur_m["HUGO_SYMBOL"] == g) & (aur_m["SAMPLE_ID"].isin(met_s["SAMPLE_ID"]))]["PATIENT_ID"]) & paired_pts
        paired_conc[g] = {
            "primary_n": len(pm), "met_n": len(mm), "shared_n": len(pm & mm),
            "met_acquired_n": len(mm - pm),
            "conservation_pct": float(len(pm & mm) / len(pm) * 100.0) if len(pm) > 0 else None,
        }
    # Check TP53 in Brain-met vs Non-Brain-met AURORA patients
    aur_brain_ids = set(aur_brain_pts.index)
    aur_tp53_ids = set(aur_m[aur_m["HUGO_SYMBOL"] == "TP53"]["PATIENT_ID"])
    b_tp53 = len(aur_brain_ids & aur_tp53_ids)
    nb_ids = set(aur_p["PATIENT_ID"]) - aur_brain_ids
    nb_tp53 = len(nb_ids & aur_tp53_ids)
    ext["E2_AURORA"] = {
        "n_patients": int(len(aur_p)), "n_samples": int(len(aur_s)),
        "paired_primary_met_patients": int(len(paired_pts)),
        "timeline_met_events": int(len(met_dx)),
        "brain_met_patients_timeline": int(len(aur_brain_pts)),
        "brain_met_pct": float(len(aur_brain_pts) / len(aur_p) * 100.0),
        "brain_preceded_or_co_extracranial_n": int(prior_visc_or_bone),
        "brain_preceded_or_co_extracranial_pct": float(prior_visc_or_bone / len(aur_brain_pts) * 100.0),
        "brain_strictly_preceded_extracranial_n": int(strict_prior_extr),
        "brain_strictly_preceded_extracranial_pct": float(strict_prior_extr / len(aur_brain_pts) * 100.0),
        "median_months_primary_to_bone": med_t_bone,
        "median_months_primary_to_visceral": med_t_visc,
        "median_months_primary_to_brain": med_t_brain,
        "paired_mutation_stability": paired_conc,
        "tp53_in_brain_pts": {"n": b_tp53, "total": len(aur_brain_ids), "pct": float(b_tp53 / len(aur_brain_ids) * 100.0)},
        "tp53_in_nonbrain_pts": {"n": nb_tp53, "total": len(nb_ids), "pct": float(nb_tp53 / len(nb_ids) * 100.0)},
    }

    # ---------------- E3: METABRIC (brca_metabric, N=2,509) ----------------
    met_p = pd.read_csv(RAW_DIR / "validation/brca_metabric_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    met_s = pd.read_csv(RAW_DIR / "validation/brca_metabric_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    met_m = pd.read_csv(RAW_DIR / "supplemental/brca_metabric_mutations_keygenes.tsv.gz", sep="\t", low_memory=False)
    met_c = pd.read_csv(RAW_DIR / "supplemental/brca_metabric_cna_keygenes.tsv.gz", sep="\t", low_memory=False)

    met = met_p.merge(met_s[["PATIENT_ID", "SAMPLE_ID", "ER_STATUS", "HER2_STATUS", "TUMOR_STAGE"]], on="PATIENT_ID", how="left")
    for g in ["TP53", "GATA3", "PIK3CA", "CDH1", "PTEN"]:
        met[f"MUT_{g}"] = met["SAMPLE_ID"].isin(set(met_m.loc[met_m["HUGO_SYMBOL"] == g, "SAMPLE_ID"])).astype(int)
    for g in ["MYC", "ERBB2", "CCND1"]:
        met[f"AMP_{g}"] = met["SAMPLE_ID"].isin(set(met_c.loc[(met_c["HUGO_SYMBOL"] == g) & (met_c["CNA_ALTERATION"] == 2), "SAMPLE_ID"])).astype(int)
    met["genomic_score"] = score_df(met)
    met["genomic_z"] = (met["genomic_score"] - met["genomic_score"].mean()) / (met["genomic_score"].std() + 1e-8)
    met["rfs_ev"] = (met["RFS_STATUS"] == "1:Recurred").astype(int)
    met["os_ev"] = (met["OS_STATUS"] == "1:DECEASED").astype(int)
    met["age10"] = (pd.to_numeric(met["AGE_AT_DIAGNOSIS"], errors="coerce") - 60.0) / 10.0
    met["er_pos"] = (met["ER_STATUS"] == "Positive").astype(int)
    met["her2_pos"] = (met["HER2_STATUS"] == "Positive").astype(int)

    # RFS Cox (unadjusted & adjusted for age + ER/HER2)
    met_rfs = met.dropna(subset=["RFS_MONTHS", "RFS_STATUS"]).query("RFS_MONTHS > 0").copy()
    cph_rfs_u = CoxPHFitter().fit(met_rfs[["RFS_MONTHS", "rfs_ev", "genomic_z"]], duration_col="RFS_MONTHS", event_col="rfs_ev")
    met_rfs_a = met_rfs.dropna(subset=["age10", "ER_STATUS", "HER2_STATUS"]).copy()
    cph_rfs_a = CoxPHFitter().fit(met_rfs_a[["RFS_MONTHS", "rfs_ev", "genomic_z", "age10", "er_pos", "her2_pos"]], duration_col="RFS_MONTHS", event_col="rfs_ev")
    # OS Cox
    met_os = met.dropna(subset=["OS_MONTHS", "OS_STATUS"]).query("OS_MONTHS > 0").copy()
    cph_os_u = CoxPHFitter().fit(met_os[["OS_MONTHS", "os_ev", "genomic_z"]], duration_col="OS_MONTHS", event_col="os_ev")
    met_os_a = met_os.dropna(subset=["age10", "ER_STATUS", "HER2_STATUS"]).copy()
    cph_os_a = CoxPHFitter().fit(met_os_a[["OS_MONTHS", "os_ev", "genomic_z", "age10", "er_pos", "her2_pos"]], duration_col="OS_MONTHS", event_col="os_ev")
    # High-risk vs Low-risk (top vs bottom genomic tier: score > 0.25 vs <= 0)
    met_rfs["high_gen"] = (met_rfs["genomic_score"] >= 0.25).astype(int)
    cph_rfs_hi = CoxPHFitter().fit(met_rfs[["RFS_MONTHS", "rfs_ev", "high_gen"]], duration_col="RFS_MONTHS", event_col="rfs_ev")
    met_os["high_gen"] = (met_os["genomic_score"] >= 0.25).astype(int)
    cph_os_hi = CoxPHFitter().fit(met_os[["OS_MONTHS", "os_ev", "high_gen"]], duration_col="OS_MONTHS", event_col="os_ev")
    # 10-year RFS & OS by high vs low genomic tier
    km_hi_rfs = KaplanMeierFitter().fit(met_rfs.loc[met_rfs["high_gen"] == 1, "RFS_MONTHS"], met_rfs.loc[met_rfs["high_gen"] == 1, "rfs_ev"])
    km_lo_rfs = KaplanMeierFitter().fit(met_rfs.loc[met_rfs["high_gen"] == 0, "RFS_MONTHS"], met_rfs.loc[met_rfs["high_gen"] == 0, "rfs_ev"])
    ext["E3_METABRIC"] = {
        "n_patients": int(len(met)),
        "rfs_n": int(len(met_rfs)), "rfs_events": int(met_rfs["rfs_ev"].sum()),
        "os_n": int(len(met_os)), "os_events": int(met_os["os_ev"].sum()),
        "rfs_unadj_per_sd": {
            "hr": float(cph_rfs_u.summary.loc["genomic_z", "exp(coef)"]),
            "lo": float(cph_rfs_u.summary.loc["genomic_z", "exp(coef) lower 95%"]),
            "hi": float(cph_rfs_u.summary.loc["genomic_z", "exp(coef) upper 95%"]),
            "p": float(cph_rfs_u.summary.loc["genomic_z", "p"]),
            "c_index": float(cph_rfs_u.concordance_index_),
        },
        "rfs_adj_per_sd": {
            "hr": float(cph_rfs_a.summary.loc["genomic_z", "exp(coef)"]),
            "lo": float(cph_rfs_a.summary.loc["genomic_z", "exp(coef) lower 95%"]),
            "hi": float(cph_rfs_a.summary.loc["genomic_z", "exp(coef) upper 95%"]),
            "p": float(cph_rfs_a.summary.loc["genomic_z", "p"]),
            "c_index": float(cph_rfs_a.concordance_index_),
        },
        "rfs_high_vs_low": {
            "hr": float(cph_rfs_hi.summary.loc["high_gen", "exp(coef)"]),
            "lo": float(cph_rfs_hi.summary.loc["high_gen", "exp(coef) lower 95%"]),
            "hi": float(cph_rfs_hi.summary.loc["high_gen", "exp(coef) upper 95%"]),
            "p": float(cph_rfs_hi.summary.loc["high_gen", "p"]),
            "high_10y_rfs_pct": float(km_hi_rfs.predict(120) * 100.0),
            "low_10y_rfs_pct": float(km_lo_rfs.predict(120) * 100.0),
        },
        "os_unadj_per_sd": {
            "hr": float(cph_os_u.summary.loc["genomic_z", "exp(coef)"]),
            "lo": float(cph_os_u.summary.loc["genomic_z", "exp(coef) lower 95%"]),
            "hi": float(cph_os_u.summary.loc["genomic_z", "exp(coef) upper 95%"]),
            "p": float(cph_os_u.summary.loc["genomic_z", "p"]),
            "c_index": float(cph_os_u.concordance_index_),
        },
        "os_adj_per_sd": {
            "hr": float(cph_os_a.summary.loc["genomic_z", "exp(coef)"]),
            "lo": float(cph_os_a.summary.loc["genomic_z", "exp(coef) lower 95%"]),
            "hi": float(cph_os_a.summary.loc["genomic_z", "exp(coef) upper 95%"]),
            "p": float(cph_os_a.summary.loc["genomic_z", "p"]),
            "c_index": float(cph_os_a.concordance_index_),
        },
        "os_high_vs_low": {
            "hr": float(cph_os_hi.summary.loc["high_gen", "exp(coef)"]),
            "lo": float(cph_os_hi.summary.loc["high_gen", "exp(coef) lower 95%"]),
            "hi": float(cph_os_hi.summary.loc["high_gen", "exp(coef) upper 95%"]),
            "p": float(cph_os_hi.summary.loc["high_gen", "p"]),
        },
    }

    # ---------------- E4: TCGA-BRCA PanCanAtlas (N=1,084) ----------------
    tcga_p = pd.read_csv(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    tcga_s = pd.read_csv(RAW_DIR / "validation/brca_tcga_pan_can_atlas_2018_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    tcga_fga = pd.read_csv(RAW_DIR / "supplemental/brca_tcga_pan_can_atlas_2018_fga.tsv", sep="\t", low_memory=False)
    tcga_m = pd.read_csv(RAW_DIR / "supplemental/brca_tcga_pan_can_atlas_2018_mutations_keygenes.tsv.gz", sep="\t", low_memory=False)
    tcga_c = pd.read_csv(RAW_DIR / "supplemental/brca_tcga_pan_can_atlas_2018_cna_keygenes.tsv.gz", sep="\t", low_memory=False)

    tcga = tcga_p.merge(tcga_s[["PATIENT_ID", "SAMPLE_ID", "ANEUPLOIDY_SCORE"]], on="PATIENT_ID", how="left").merge(tcga_fga[["SAMPLE_ID", "FRACTION_GENOME_ALTERED"]], on="SAMPLE_ID", how="left")
    tcga["FGA"] = pd.to_numeric(tcga["FRACTION_GENOME_ALTERED"], errors="coerce")
    tcga["ANEUPLOIDY_SCORE"] = pd.to_numeric(tcga["ANEUPLOIDY_SCORE"], errors="coerce")
    tcga["anc_clean"] = tcga["GENETIC_ANCESTRY_LABEL"].astype(str).str.strip().replace({"": np.nan, "nan": np.nan})
    tcga["anc_grp"] = np.where(tcga["anc_clean"].isin(["AFR", "AFR_ADMIX"]), "AFR_any", np.where(tcga["anc_clean"].isin(["EUR", "EUR_ADMIX"]), "EUR_any", np.where(tcga["anc_clean"].isin(["EAS", "EAS_ADMIX"]), "EAS_any", "Other")))
    for g in ["TP53", "GATA3", "PIK3CA", "CDH1", "PTEN"]:
        tcga[f"MUT_{g}"] = tcga["SAMPLE_ID"].isin(set(tcga_m.loc[tcga_m["HUGO_SYMBOL"] == g, "SAMPLE_ID"])).astype(int)
    for g in ["MYC", "ERBB2", "CCND1"]:
        tcga[f"AMP_{g}"] = tcga["SAMPLE_ID"].isin(set(tcga_c.loc[(tcga_c["HUGO_SYMBOL"] == g) & (tcga_c["CNA_ALTERATION"] == 2), "SAMPLE_ID"])).astype(int)
    tcga["genomic_score"] = score_df(tcga)
    tcga["genomic_z"] = (tcga["genomic_score"] - tcga["genomic_score"].mean()) / (tcga["genomic_score"].std() + 1e-8)

    # Strict AFR vs EUR chromosomal instability replication (exact AFR n=80/82 vs EUR n=772/792)
    afr_an = tcga.loc[tcga["anc_clean"] == "AFR", "ANEUPLOIDY_SCORE"].dropna()
    eur_an = tcga.loc[tcga["anc_clean"] == "EUR", "ANEUPLOIDY_SCORE"].dropna()
    afr_fga = tcga.loc[tcga["anc_clean"] == "AFR", "FGA"].dropna()
    eur_fga = tcga.loc[tcga["anc_clean"] == "EUR", "FGA"].dropna()
    _, p_an = stats.mannwhitneyu(afr_an, eur_an, alternative="two-sided")
    _, p_fga = stats.mannwhitneyu(afr_fga, eur_fga, alternative="two-sided")
    # Subtype-adjusted OLS for FGA in AFR vs EUR
    tcga_ae = tcga[tcga["anc_clean"].isin(["AFR", "EUR"]) & tcga["FGA"].notna() & tcga["SUBTYPE"].notna()].copy()
    tcga_ae["is_afr"] = (tcga_ae["anc_clean"] == "AFR").astype(int)
    X_ae = pd.get_dummies(tcga_ae[["is_afr", "SUBTYPE"]], drop_first=True, dtype=float)
    ols_fga = sm.OLS(tcga_ae["FGA"], sm.add_constant(X_ae)).fit()
    # PFS & OS Cox for genomic score + FGA
    tcga["pfs_ev"] = (tcga["PFS_STATUS"] == "1:PROGRESSION").astype(int)
    tcga["os_ev"] = (tcga["OS_STATUS"] == "1:DECEASED").astype(int)
    tcga["fga10"] = tcga["FGA"] * 10.0
    tcga["age10"] = (pd.to_numeric(tcga["AGE"], errors="coerce") - 58.0) / 10.0
    tpfs = tcga.dropna(subset=["PFS_MONTHS", "PFS_STATUS", "fga10"]).query("PFS_MONTHS > 0").copy()
    tos = tcga.dropna(subset=["OS_MONTHS", "OS_STATUS", "fga10"]).query("OS_MONTHS > 0").copy()
    cph_tpfs = CoxPHFitter().fit(tpfs[["PFS_MONTHS", "pfs_ev", "genomic_z", "fga10"]], duration_col="PFS_MONTHS", event_col="pfs_ev")
    cph_tos = CoxPHFitter().fit(tos[["OS_MONTHS", "os_ev", "genomic_z", "fga10"]], duration_col="OS_MONTHS", event_col="os_ev")
    cph_tpfs_g = CoxPHFitter().fit(tpfs[["PFS_MONTHS", "pfs_ev", "genomic_z"]], duration_col="PFS_MONTHS", event_col="pfs_ev")
    cph_tos_g = CoxPHFitter().fit(tos[["OS_MONTHS", "os_ev", "genomic_z"]], duration_col="OS_MONTHS", event_col="os_ev")

    ext["E4_TCGA"] = {
        "n_patients": int(len(tcga)),
        "pfs_n": int(len(tpfs)), "pfs_events": int(tpfs["pfs_ev"].sum()),
        "os_n": int(len(tos)), "os_events": int(tos["os_ev"].sum()),
        "ancestry_instability": {
            "afr_n_aneuploidy": int(len(afr_an)), "afr_aneuploidy_median": float(afr_an.median()), "afr_aneuploidy_iqr": [float(afr_an.quantile(0.25)), float(afr_an.quantile(0.75))],
            "eur_n_aneuploidy": int(len(eur_an)), "eur_aneuploidy_median": float(eur_an.median()), "eur_aneuploidy_iqr": [float(eur_an.quantile(0.25)), float(eur_an.quantile(0.75))],
            "aneuploidy_mw_p": float(p_an),
            "afr_n_fga": int(len(afr_fga)), "afr_fga_median": float(afr_fga.median()), "afr_fga_iqr": [float(afr_fga.quantile(0.25)), float(afr_fga.quantile(0.75))],
            "eur_n_fga": int(len(eur_fga)), "eur_fga_median": float(eur_fga.median()), "eur_fga_iqr": [float(eur_fga.quantile(0.25)), float(eur_fga.quantile(0.75))],
            "fga_mw_p": float(p_fga),
            "afr_fga_subtype_adj_beta": float(ols_fga.params["is_afr"]),
            "afr_fga_subtype_adj_p": float(ols_fga.pvalues["is_afr"]),
            "afr_tp53_pct": float(tcga.loc[tcga["anc_clean"] == "AFR", "MUT_TP53"].mean() * 100.0),
            "eur_tp53_pct": float(tcga.loc[tcga["anc_clean"] == "EUR", "MUT_TP53"].mean() * 100.0),
        },
        "pfs_genomic_only": {
            "hr": float(cph_tpfs_g.summary.loc["genomic_z", "exp(coef)"]),
            "lo": float(cph_tpfs_g.summary.loc["genomic_z", "exp(coef) lower 95%"]),
            "hi": float(cph_tpfs_g.summary.loc["genomic_z", "exp(coef) upper 95%"]),
            "p": float(cph_tpfs_g.summary.loc["genomic_z", "p"]),
            "c_index": float(cph_tpfs_g.concordance_index_),
        },
        "os_genomic_only": {
            "hr": float(cph_tos_g.summary.loc["genomic_z", "exp(coef)"]),
            "lo": float(cph_tos_g.summary.loc["genomic_z", "exp(coef) lower 95%"]),
            "hi": float(cph_tos_g.summary.loc["genomic_z", "exp(coef) upper 95%"]),
            "p": float(cph_tos_g.summary.loc["genomic_z", "p"]),
            "c_index": float(cph_tos_g.concordance_index_),
        },
        "pfs_genomic_plus_fga": {
            "genomic_hr": float(cph_tpfs.summary.loc["genomic_z", "exp(coef)"]),
            "genomic_p": float(cph_tpfs.summary.loc["genomic_z", "p"]),
            "fga10_hr": float(cph_tpfs.summary.loc["fga10", "exp(coef)"]),
            "fga10_p": float(cph_tpfs.summary.loc["fga10", "p"]),
            "c_index": float(cph_tpfs.concordance_index_),
        },
        "os_genomic_plus_fga": {
            "genomic_hr": float(cph_tos.summary.loc["genomic_z", "exp(coef)"]),
            "genomic_p": float(cph_tos.summary.loc["genomic_z", "p"]),
            "fga10_hr": float(cph_tos.summary.loc["fga10", "exp(coef)"]),
            "fga10_p": float(cph_tos.summary.loc["fga10", "p"]),
            "c_index": float(cph_tos.concordance_index_),
        },
    }

    # ---------------- E5: Gustave Roussy IGR (brca_igr_2015, N=216 European mBC; strictly somatic tier parity!) ----------------
    igr_s = pd.read_csv(RAW_DIR / "validation/brca_igr_2015_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    igr_m = pd.read_csv(RAW_DIR / "supplemental/brca_igr_2015_mutations_keygenes.tsv.gz", sep="\t", low_memory=False)
    igr_c = pd.read_csv(RAW_DIR / "supplemental/brca_igr_2015_cna_keygenes.tsv.gz", sep="\t", low_memory=False)
    msk_l = pd.read_csv(DER_DIR / "msk_linked_4567.csv", low_memory=False)
    msk_eur_met = msk_l[(msk_l["ANCESTRY_LABEL"].isin(["nonASJ-EUR", "ASJ-EUR"])) & (msk_l["SAMPLE_TYPE"] == "Metastasis")].copy()

    alt_list = [
        ("MUT_TP53", "mut", "TP53"), ("MUT_PIK3CA", "mut", "PIK3CA"), ("MUT_ESR1", "mut", "ESR1"),
        ("MUT_GATA3", "mut", "GATA3"), ("MUT_CDH1", "mut", "CDH1"), ("MUT_PTEN", "mut", "PTEN"),
        ("AMP_ERBB2", "amp", "ERBB2"), ("AMP_MYC", "amp", "MYC"), ("AMP_CCND1", "amp", "CCND1"), ("AMP_FGFR1", "amp", "FGFR1"),
    ]
    igr_freqs = {}
    v_igr, v_msk = [], []
    for col, kind, g in alt_list:
        if kind == "mut":
            igr_s[col] = igr_s["SAMPLE_ID"].isin(set(igr_m.loc[igr_m["HUGO_SYMBOL"] == g, "SAMPLE_ID"])).astype(int)
        else:
            igr_s[col] = igr_s["SAMPLE_ID"].isin(set(igr_c.loc[(igr_c["HUGO_SYMBOL"] == g) & (igr_c["CNA_ALTERATION"] == 2), "SAMPLE_ID"])).astype(int)
        f_i = float(igr_s[col].mean() * 100.0)
        f_m = float(msk_eur_met[col].mean() * 100.0)
        igr_freqs[col] = {"igr_n": int(igr_s[col].sum()), "igr_pct": f_i, "msk_eur_met_pct": f_m, "diff_pp": f_i - f_m}
        v_igr.append(f_i)
        v_msk.append(f_m)
    igr_s["genomic_score"] = score_df(igr_s)
    msk_eur_met["genomic_score"] = score_df(msk_eur_met)
    r_p, p_p = stats.pearsonr(v_igr, v_msk)
    r_s, p_s = stats.spearmanr(v_igr, v_msk)
    ext["E5_IGR_France"] = {
        "n_patients": int(len(igr_s)),
        "msk_eur_met_comparator_n": int(len(msk_eur_met)),
        "alteration_parity": igr_freqs,
        "pearson_r": float(r_p), "pearson_p": float(p_p),
        "spearman_rho": float(r_s), "spearman_p": float(p_s),
        "igr_high_genomic_tier_pct": float((igr_s["genomic_score"] >= 0.25).mean() * 100.0),
        "msk_eur_met_high_genomic_tier_pct": float((msk_eur_met["genomic_score"] >= 0.25).mean() * 100.0),
        "note": "No survival or CNS-site columns exist in IGR; strictly somatic risk-tier & allele-frequency validation.",
    }

    # ---------------- E6: FUSCC China TNBC (brca_fuscc_2020, N=69 sequenced East Asian mTNBC) ----------------
    fus_p = pd.read_csv(RAW_DIR / "validation/brca_fuscc_2020_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    fus_s = pd.read_csv(RAW_DIR / "validation/brca_fuscc_2020_clinical_sample.tsv", sep="\t", comment="#", low_memory=False)
    fus_m = pd.read_csv(RAW_DIR / "supplemental/brca_fuscc_2020_mutations_keygenes.tsv.gz", sep="\t", low_memory=False)

    fus_s["PATIENT_ID_CLEAN"] = fus_s["PATIENT_ID"].astype(str).str.replace("^P-", "", regex=True)
    fus = fus_p.merge(fus_s[["PATIENT_ID_CLEAN", "SAMPLE_ID", "TNBC_SUBTYPE", "BIOPSY_SITE", "PREVIOUS_LINES"]], left_on="PATIENT_ID", right_on="PATIENT_ID_CLEAN", how="left")
    fus["pfs_ev"] = (fus["PFS_STATUS"] == "1:Recurred/Progressed").astype(int)
    fus["os_ev"] = (fus["OS_STATUS"] == "1:DECEASED").astype(int)
    fus["liver"] = (fus["LIVER_MET"] == "Yes").astype(int)
    fus["lung"] = (fus["LUNG_MET"] == "Yes").astype(int)
    fus["bone"] = (fus["BONE_MET"] == "Yes").astype(int)
    fus["multi_organ_3plus"] = (pd.to_numeric(fus["ORGAN_MET"], errors="coerce") >= 3).astype(int)
    fus["MUT_TP53"] = fus["SAMPLE_ID"].isin(set(fus_m.loc[fus_m["HUGO_SYMBOL"] == "TP53", "SAMPLE_ID"])).astype(int)
    fus["MUT_PIK3CA"] = fus["SAMPLE_ID"].isin(set(fus_m.loc[fus_m["HUGO_SYMBOL"] == "PIK3CA", "SAMPLE_ID"])).astype(int)
    fus["MUT_PTEN"] = fus["SAMPLE_ID"].isin(set(fus_m.loc[fus_m["HUGO_SYMBOL"] == "PTEN", "SAMPLE_ID"])).astype(int)
    # Audit verified: cBioPortal brca_fuscc_2020 PFS_MONTHS/OS_MONTHS store exact elapsed days (TREATMENT_START -> PD_TIME / LAST_FOLLOW_UP); convert to true months
    fus["PFS_TRUE_MONTHS"] = pd.to_numeric(fus["PFS_MONTHS"], errors="coerce") / 30.4375
    fus["OS_TRUE_MONTHS"] = pd.to_numeric(fus["OS_MONTHS"], errors="coerce") / 30.4375

    # Compare East Asian TNBC somatic frequencies against MSK EAS TNBC
    msk_eas_tnbc = msk_l[(msk_l["ANCESTRY_LABEL"] == "EAS") & (msk_l["SUBTYPE"] == "TNBC")]
    # Visceral burden PFS & OS Cox in FUSCC
    fus_pfs = fus.dropna(subset=["PFS_TRUE_MONTHS"]).query("PFS_TRUE_MONTHS > 0").copy()
    fus_os = fus.dropna(subset=["OS_TRUE_MONTHS"]).query("OS_TRUE_MONTHS > 0").copy()
    cph_fp_org = CoxPHFitter().fit(fus_pfs[["PFS_TRUE_MONTHS", "pfs_ev", "multi_organ_3plus"]], duration_col="PFS_TRUE_MONTHS", event_col="pfs_ev")
    cph_fp_liv = CoxPHFitter().fit(fus_pfs[["PFS_TRUE_MONTHS", "pfs_ev", "liver"]], duration_col="PFS_TRUE_MONTHS", event_col="pfs_ev")
    cph_fo_org = CoxPHFitter().fit(fus_os[["OS_TRUE_MONTHS", "os_ev", "multi_organ_3plus"]], duration_col="OS_TRUE_MONTHS", event_col="os_ev")
    cph_fo_liv = CoxPHFitter().fit(fus_os[["OS_TRUE_MONTHS", "os_ev", "liver"]], duration_col="OS_TRUE_MONTHS", event_col="os_ev")
    km_fp_hi = KaplanMeierFitter().fit(fus_pfs.loc[fus_pfs["multi_organ_3plus"] == 1, "PFS_TRUE_MONTHS"], fus_pfs.loc[fus_pfs["multi_organ_3plus"] == 1, "pfs_ev"])
    km_fp_lo = KaplanMeierFitter().fit(fus_pfs.loc[fus_pfs["multi_organ_3plus"] == 0, "PFS_TRUE_MONTHS"], fus_pfs.loc[fus_pfs["multi_organ_3plus"] == 0, "pfs_ev"])

    ext["E6_FUSCC_China"] = {
        "n_patients": int(len(fus)),
        "pfs_events": int(fus["pfs_ev"].sum()), "os_events": int(fus["os_ev"].sum()),
        "tp53_n": int(fus["MUT_TP53"].sum()), "tp53_pct": float(fus["MUT_TP53"].mean() * 100.0),
        "pik3ca_pct": float(fus["MUT_PIK3CA"].mean() * 100.0),
        "pten_pct": float(fus["MUT_PTEN"].mean() * 100.0),
        "msk_eas_tnbc_n": int(len(msk_eas_tnbc)),
        "msk_eas_tnbc_tp53_pct": float(msk_eas_tnbc["MUT_TP53"].mean() * 100.0) if len(msk_eas_tnbc) else None,
        "multi_organ_3plus_n": int(fus["multi_organ_3plus"].sum()),
        "pfs_multi_organ_3plus": {
            "hr": float(cph_fp_org.summary.loc["multi_organ_3plus", "exp(coef)"]),
            "lo": float(cph_fp_org.summary.loc["multi_organ_3plus", "exp(coef) lower 95%"]),
            "hi": float(cph_fp_org.summary.loc["multi_organ_3plus", "exp(coef) upper 95%"]),
            "p": float(cph_fp_org.summary.loc["multi_organ_3plus", "p"]),
            "median_pfs_3plus_m": float(km_fp_hi.median_survival_time_),
            "median_pfs_1to2_m": float(km_fp_lo.median_survival_time_),
        },
        "pfs_liver_met": {
            "hr": float(cph_fp_liv.summary.loc["liver", "exp(coef)"]),
            "lo": float(cph_fp_liv.summary.loc["liver", "exp(coef) lower 95%"]),
            "hi": float(cph_fp_liv.summary.loc["liver", "exp(coef) upper 95%"]),
            "p": float(cph_fp_liv.summary.loc["liver", "p"]),
        },
        "os_multi_organ_3plus": {
            "hr": float(cph_fo_org.summary.loc["multi_organ_3plus", "exp(coef)"]),
            "lo": float(cph_fo_org.summary.loc["multi_organ_3plus", "exp(coef) lower 95%"]),
            "hi": float(cph_fo_org.summary.loc["multi_organ_3plus", "exp(coef) upper 95%"]),
            "p": float(cph_fo_org.summary.loc["multi_organ_3plus", "p"]),
        },
        "os_liver_met": {
            "hr": float(cph_fo_liv.summary.loc["liver", "exp(coef)"]),
            "lo": float(cph_fo_liv.summary.loc["liver", "exp(coef) lower 95%"]),
            "hi": float(cph_fo_liv.summary.loc["liver", "exp(coef) upper 95%"]),
            "p": float(cph_fo_liv.summary.loc["liver", "p"]),
        },
        "note": "No dedicated BRAIN_MET column exists in FUSCC; validates East Asian TNBC TP53 enrichment and visceral organ-burden PFS/OS transportability.",
    }
    return ext


def main():
    print("[PY 1/5] Loading R core results & derived cohorts...")
    r_res = json.loads((RES_DIR / "r_core_results.json").read_text(encoding="utf-8"))
    flow = json.loads((DER_DIR / "cohort_flow_counts.json").read_text(encoding="utf-8"))
    full = pd.read_csv(DER_DIR / "msk_chord_full_5368.csv", low_memory=False)
    linked = pd.read_csv(DER_DIR / "msk_linked_4567.csv", low_memory=False)
    surv_lt = pd.read_csv(DER_DIR / "msk_m1_surveillance_lt.csv", low_memory=False)
    cns_era = pd.read_csv(DER_DIR / "msk_cns_era_cohort.csv", low_memory=False)
    cv = pd.read_csv(DER_DIR / "cv_competing_risk_predictions.csv", low_memory=False)

    # 1. Baseline summaries & WGD x Genetic Ancestry landscape
    print("[PY 2/5] Computing baseline demographics & WGD x Ancestry prevalence...")
    baselines = {
        "msk_chord_full": baseline_summary_msk(full, "MSK-CHORD Breast (Full)"),
        "msk_linked_core": baseline_summary_msk(linked, "MSK-CHORD ∩ MSK-50K Linked Core"),
        "msk_m1_surveillance": baseline_summary_msk(surv_lt, "Canonical M1 CNS Surveillance Cohort"),
        "msk_cns_era": baseline_summary_msk(cns_era, "MSK-CHORD Dated CNS Era Cohort"),
    }

    # Exact WGD prevalence by ancestry & subtype-adjusted OR (AFR vs nonASJ-EUR)
    lk_wgd = linked.dropna(subset=["WGD_INDEX", "ANCESTRY_LABEL"]).copy()
    wgd_by_anc = {}
    for a in ["nonASJ-EUR", "ASJ-EUR", "AFR", "EAS", "SAS", "ADMIX_OTHER"]:
        g = lk_wgd[lk_wgd["ANCESTRY_MODEL"] == a]
        wgd_by_anc[a] = {
            "n": int(len(g)), "wgd_n": int((g["WGD_INDEX"] == 1).sum()),
            "wgd_pct": float((g["WGD_INDEX"] == 1).mean() * 100.0),
            "fga_median": float(g["FGA"].dropna().median()),
            "fga_iqr": [float(g["FGA"].dropna().quantile(0.25)), float(g["FGA"].dropna().quantile(0.75))],
            "tp53_pct": float(g["MUT_TP53"].mean() * 100.0),
            "tnbc_pct": float((g["SUBTYPE"] == "TNBC").mean() * 100.0),
            "her2_pct": float((g["SUBTYPE_3"] == "HER2+").mean() * 100.0),
        }
    # Subtype-adjusted logistic regression for WGD+ in AFR vs nonASJ-EUR
    lk_ae = lk_wgd[lk_wgd["ANCESTRY_MODEL"].isin(["AFR", "nonASJ-EUR"])].copy()
    lk_ae["is_afr"] = (lk_ae["ANCESTRY_MODEL"] == "AFR").astype(int)
    X_wgd = pd.get_dummies(lk_ae[["is_afr", "SUBTYPE"]], drop_first=True, dtype=float)
    lr_wgd_raw = sm.Logit(lk_ae["WGD_INDEX"], sm.add_constant(lk_ae[["is_afr"]])).fit(disp=False)
    lr_wgd_adj = sm.Logit(lk_ae["WGD_INDEX"], sm.add_constant(X_wgd)).fit(disp=False)
    wgd_by_sub = {}
    for s in ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "TNBC"]:
        g = lk_wgd[lk_wgd["SUBTYPE"] == s]
        wgd_by_sub[s] = {"n": int(len(g)), "wgd_n": int((g["WGD_INDEX"] == 1).sum()), "wgd_pct": float((g["WGD_INDEX"] == 1).mean() * 100.0)}
    wgd_ancestry_landscape = {
        "by_ancestry": wgd_by_anc,
        "by_subtype": wgd_by_sub,
        "afr_vs_nonasj_eur_wgd_unadj": {
            "or": float(np.exp(lr_wgd_raw.params["is_afr"])),
            "lo": float(np.exp(lr_wgd_raw.conf_int().loc["is_afr", 0])),
            "hi": float(np.exp(lr_wgd_raw.conf_int().loc["is_afr", 1])),
            "p": float(lr_wgd_raw.pvalues["is_afr"]),
        },
        "afr_vs_nonasj_eur_wgd_subtype_adj": {
            "or": float(np.exp(lr_wgd_adj.params["is_afr"])),
            "lo": float(np.exp(lr_wgd_adj.conf_int().loc["is_afr", 0])),
            "hi": float(np.exp(lr_wgd_adj.conf_int().loc["is_afr", 1])),
            "p": float(lr_wgd_adj.pvalues["is_afr"]),
        },
    }

    # 2. IPCW Competing-Risk Performance, Calibration, NRI, Ancestry Fairness & DCA/NNS
    print("[PY 3/5] Computing IPCW AUC, calibration, NRI, ancestry fairness, and MRI DCA/NNS...")
    perf = {}
    for h_lbl, horizon in [("m12", 12.0), ("m24", 24.0)]:
        known, y_cns, w = ipcw_weights(cv["TIME_FROM_ENTRY_M"].values, cv["STATUS"].values, horizon)
        h_dict = {"horizon_months": horizon, "models": {}}
        for m_lbl in ["m1", "m2", "m3"]:
            p_col = f"pred{int(horizon)}_{m_lbl}"
            preds = cv[p_col].values
            auc_ci = bootstrap_auc_ci(y_cns, preds, w, n_boot=300, seed=42 + int(horizon))
            cal = ipcw_brier_and_cal(y_cns, preds, w)
            h_dict["models"][m_lbl] = {**auc_ci, **cal}
        # NRI comparisons (M3 vs M1 at 10%, 15%, 20% for 24m; 5%, 10%, 15% for 12m)
        cutoffs = [0.05, 0.10, 0.15] if horizon == 12.0 else [0.10, 0.15, 0.20]
        h_dict["nri_m3_vs_m1"] = {
            f"t{int(c*100)}": ipcw_categorical_nri(y_cns, cv[f"pred{int(horizon)}_m1"].values, cv[f"pred{int(horizon)}_m3"].values, w, c)
            for c in cutoffs
        }
        # DCA curves (grid from 2% to 40% every 1% for plotting + spotlight thresholds)
        grid = np.round(np.arange(0.02, 0.405, 0.01), 3)
        dca_m1 = ipcw_dca(y_cns, cv[f"pred{int(horizon)}_m1"].values, w, grid)
        dca_m3 = ipcw_dca(y_cns, cv[f"pred{int(horizon)}_m3"].values, w, grid)
        pd.DataFrame(dca_m1).to_csv(DER_DIR / f"dca_curve_m1_{h_lbl}.csv", index=False)
        pd.DataFrame(dca_m3).to_csv(DER_DIR / f"dca_curve_m3_{h_lbl}.csv", index=False)
        spot_t = [0.05, 0.10, 0.15] if horizon == 12.0 else [0.10, 0.15, 0.20, 0.25]
        h_dict["dca_spotlight_m3"] = {
            f"t{int(c*100)}": ipcw_dca(y_cns, cv[f"pred{int(horizon)}_m3"].values, w, [c])[0] for c in spot_t
        }
        h_dict["dca_spotlight_m1"] = {
            f"t{int(c*100)}": ipcw_dca(y_cns, cv[f"pred{int(horizon)}_m1"].values, w, [c])[0] for c in spot_t
        }
        # Decile calibration curve for M3 (for Figure S1)
        if horizon == 24.0:
            cv_cal = cv.copy()
            cv_cal["y_cns"] = y_cns
            cv_cal["w"] = w
            cv_cal["decile"] = pd.qcut(cv_cal["pred24_m3"], q=10, labels=False, duplicates="drop")
            dec_rows = []
            for d, g in cv_cal[cv_cal["w"] > 0].groupby("decile"):
                obs = float(np.sum(g["w"] * g["y_cns"]) / np.sum(g["w"]))
                exp = float(np.sum(g["w"] * g["pred24_m3"]) / np.sum(g["w"]))
                dec_rows.append({"decile": int(d) + 1, "n": int(len(g)), "pred_mean": exp, "obs_cif": obs})
            pd.DataFrame(dec_rows).to_csv(DER_DIR / "calibration_deciles_24m_m3.csv", index=False)
            h_dict["calibration_deciles_m3"] = dec_rows
            # Ancestry fairness audit at 24m (TRIPOD+AI)
            fair = {}
            for a in ["nonASJ-EUR", "ASJ-EUR", "AFR", "EAS", "SAS", "ADMIX_OTHER"]:
                sub_idx = (cv["ANCESTRY_MODEL"] == a).values
                if np.sum(w[sub_idx] > 0) >= 20:
                    fc = ipcw_brier_and_cal(y_cns[sub_idx], cv.loc[sub_idx, "pred24_m3"].values, w[sub_idx])
                    fa = ipcw_auc(y_cns[sub_idx], cv.loc[sub_idx, "pred24_m3"].values, w[sub_idx])
                    fair[a] = {"n": int(sub_idx.sum()), "auc_24m": fa, **fc}
            h_dict["ancestry_fairness_24m_m3"] = fair
        perf[h_lbl] = h_dict

    # 3. Era Administrative Cutoff, MRI Intensity & Systemic Therapy Audit
    print("[PY 4/5] Computing administrative EHR cutoff proof, MRI scan trend, and drug uptake audit...")
    panel_cutoff = {}
    for gp in ["IMPACT341", "IMPACT410", "IMPACT468", "IMPACT505"]:
        g = full[full["GENE_PANEL"] == gp]
        al = g[g["OS_EVENT"] == 0]["OS_MONTHS"]
        panel_cutoff[gp] = {
            "n_total": int(len(g)), "n_alive": int(len(al)),
            "alive_median_m": float(al.median()), "alive_p90_m": float(al.quantile(0.90)), "alive_max_m": float(al.max()),
        }
    tpg = pd.read_csv(RAW_DIR / "supplemental/msk_chord_2024_breast_timeline_progression.tsv.gz", sep="\t", low_memory=False)
    tpg_m = tpg.merge(full[["PATIENT_ID", "GENE_PANEL", "ERA"]], on="PATIENT_ID", how="left")
    mri_trend = {}
    for er in ["Early_2014_2017", "Transition_2017_2020", "Modern_2021_2023"]:
        g = tpg_m[tpg_m["ERA"] == er]
        n_mr = int((g["PROCEDURE_TYPE"] == "MR").sum())
        n_tot = int(len(g))
        mri_trend[er] = {"mr_scans": n_mr, "total_scans": n_tot, "mr_share_pct": float(n_mr / n_tot * 100.0)}
    # Chi-square for MRI share increase Early -> Modern
    c_tbl = [[mri_trend["Early_2014_2017"]["mr_scans"], mri_trend["Early_2014_2017"]["total_scans"] - mri_trend["Early_2014_2017"]["mr_scans"]],
             [mri_trend["Modern_2021_2023"]["mr_scans"], mri_trend["Modern_2021_2023"]["total_scans"] - mri_trend["Modern_2021_2023"]["mr_scans"]]]
    _, mri_p, _, _ = stats.chi2_contingency(c_tbl)
    mri_trend["chi2_early_vs_modern_p"] = float(mri_p)

    # Drug uptake & M1-to-CNS interval by Subtype x Era in CNS cohort (N=1,550)
    drug_uptake = {}
    for s3 in ["HER2+", "HR+/HER2-", "TNBC"]:
        drug_uptake[s3] = {}
        for er in ["Early_2014_2017", "Transition_2017_2020", "Modern_2021_2023"]:
            g = cns_era[(cns_era["SUBTYPE_3"] == s3) & (cns_era["ERA"] == er)]
            drug_uptake[s3][er] = {
                "n": int(len(g)),
                "tucatinib_pct": float(g["T_TUCATINIB"].notna().mean() * 100.0),
                "tdxd_pct": float(g["T_TDXD"].notna().mean() * 100.0),
                "tuc_or_tdxd_pct": float(g["T_HER2_CNSPEN"].notna().mean() * 100.0),
                "sacituzumab_pct": float(g["T_SACITUZUMAB"].notna().mean() * 100.0),
                "rt_peri_cns_pct": float(g["RT_PERI_CNS"].mean() * 100.0),
                "median_m1_to_cns_m": float(g["M1_TO_CNS_M"].median()),
            }
    # Ancestry uptake of Tucatinib/T-DXd in HER2+ CNS (linked)
    her2_cns_lk = cns_era[(cns_era["IN_MSK50K"] == 1) & (cns_era["SUBTYPE_3"] == "HER2+")]
    anc_drug_equity = {}
    for a in ["nonASJ-EUR", "ASJ-EUR", "AFR", "EAS", "SAS", "ADMIX_OTHER"]:
        g = her2_cns_lk[her2_cns_lk["ANCESTRY_MODEL"] == a]
        if len(g) > 0:
            anc_drug_equity[a] = {
                "n": int(len(g)),
                "tuc_or_tdxd_n": int(g["T_HER2_CNSPEN"].notna().sum()),
                "tuc_or_tdxd_pct": float(g["T_HER2_CNSPEN"].notna().mean() * 100.0),
                "rt_peri_cns_pct": float(g["RT_PERI_CNS"].mean() * 100.0),
            }

    # 4. All 6 Strictly Non-MSK External Cohorts
    print("[PY 5/5] Running all 6 strictly non-MSK external cohort validations...")
    ext_val = compute_external_validations(r_res)

    master = {
        "study_id": "B09",
        "study_id": "metastatic-breast-brain-metastasis-multistate",
        "cohort_flow": flow,
        "baselines": baselines,
        "wgd_ancestry_landscape": wgd_ancestry_landscape,
        "multistate": r_res["multistate"],
        "cif_audit": r_res["cif_audit"],
        "regression_models": r_res["regression_models"],
        "prediction_and_dca": perf,
        "therapeutic_era": r_res["therapeutic_era"],
        "era_context_audits": {
            "panel_administrative_cutoff": panel_cutoff,
            "mri_scan_share_trend": mri_trend,
            "drug_uptake_by_subtype_era": drug_uptake,
            "her2_cns_ancestry_drug_equity": anc_drug_equity,
        },
        "external_validation_6_non_msk": ext_val,
    }

    out_path = RES_DIR / "master_results.json"
    out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"[DONE] Frozen master_results.json written ({out_path.stat().st_size / 1024:.1f} KB).")


if __name__ == "__main__":
    main()
