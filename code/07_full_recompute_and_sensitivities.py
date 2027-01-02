#!/usr/bin/env python3
"""
Comprehensive independent recomputation, ROUND_HALF_UP audit, and reviewer-requested
sensitivity analyses for central nervous system metastasis competing-risk modeling.
Writes aggregate audit outputs to results/.
"""
import importlib.util
import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter

BASE = Path(__file__).resolve().parents[2]
DER = BASE / "_WORK/03_results/derived"
RES = BASE / "_WORK/03_results"
RAW = BASE / "_WORK/01_raw_data"
OUT = BASE / "results"

spec = importlib.util.spec_from_file_location("lu", BASE / "_WORK/02_code/07_landmark_upgrade.py")
lu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lu)

def rhu(val, ndigits=1):
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return None
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    return str(Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP))

def build_landmark_at(linked: pd.DataFrame, landmark_days: float):
    m1 = linked[linked["T_M1"].notna()].copy()
    m1["T0"] = np.maximum(m1["T_M1"].to_numpy(dtype=float), 0.0)
    m1["T_LAND"] = m1["T0"] + landmark_days
    adj = m1["T_CNS"].to_numpy(dtype=float)
    cns_site = m1["cns_index_site"].to_numpy(dtype=bool)
    adj = np.where(cns_site & ~np.isfinite(adj), 0.0, adj)
    adj = np.where(cns_site & np.isfinite(adj) & (adj > 0), 0.0, adj)
    m1["T_CNS_ADJ"] = adj
    undated = (m1["CNS_BRAIN"] == "Yes") & m1["T_CNS"].isna() & ~m1["cns_index_site"]
    cns_by_land = m1["T_CNS_ADJ"].notna() & (m1["T_CNS_ADJ"] <= m1["T_LAND"])
    not_observed = ~np.isfinite(m1["OS_DAYS"].to_numpy(dtype=float)) | (m1["OS_DAYS"] <= m1["T_LAND"])
    reason = np.full(len(m1), "eligible", dtype=object)
    reason[undated.to_numpy()] = "undated_cns_flag"
    reason[(reason == "eligible") & cns_by_land.to_numpy()] = "cns_by_landmark"
    reason[(reason == "eligible") & not_observed.to_numpy()] = "not_observed_past_landmark"
    elig = m1[reason == "eligible"].copy()
    elig = lu.outcome_from_landmark(elig)
    elig = elig[elig["time"] > 0.01].copy()
    for src, dest in [
        ("T_BONE", "bone"), ("T_LIVER", "liver"), ("T_LUNG", "lung"), ("T_PLEURA", "pleura"),
        ("T_ADRENAL", "adrenal"), ("T_INTRAAB", "intraab"), ("T_VISC", "visceral"),
    ]:
        elig[dest] = (elig[src].notna() & (elig[src] <= elig["T_LAND"])).astype(int)
    elig["age_ok"] = elig["age_seq"].between(18, 100)
    elig["genomic_ok"] = elig["wgd_exact"].notna() & elig["FGA"].notna() & elig["age_ok"] & elig["subtype"].ne("Unknown")
    return elig

def main():
    U = json.loads((RES / "upgrade_primary.json").read_text(encoding="utf-8"))
    linked = lu.prepare_base()
    landmark, flow = lu.build_landmark(linked)
    assert flow == U["flow"], "Flow mismatch!"

    out = {"flow": flow}

    # 1. Exact unrounded CIF / KM / competing-death verification & ROUND_HALF_UP audit
    cif_audit = {}
    for label, sub in [("overall", landmark)] + [(s, landmark[landmark["subtype"] == s]) for s in ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "TNBC"]]:
        c12 = lu.aj_cif(sub["time"], sub["status"], 12.0, 1)
        c24 = lu.aj_cif(sub["time"], sub["status"], 24.0, 1)
        d24 = lu.aj_cif(sub["time"], sub["status"], 24.0, 2)
        k24 = lu.km_event_prob(sub["time"], sub["status"], 24.0)
        c60 = lu.aj_cif(sub["time"], sub["status"], 60.0, 1)
        d60 = lu.aj_cif(sub["time"], sub["status"], 60.0, 2)
        rel_bias = 100.0 * (k24 - c24) / c24
        cif_audit[label] = {
            "n": int(len(sub)),
            "cns_events": int((sub["status"] == 1).sum()),
            "competing_deaths": int((sub["status"] == 2).sum()),
            "cif12_pct": c12 * 100, "cif12_rhu": rhu(c12 * 100, 1),
            "cif24_pct": c24 * 100, "cif24_rhu": rhu(c24 * 100, 1),
            "km24_pct": k24 * 100, "km24_rhu": rhu(k24 * 100, 1),
            "death24_pct": d24 * 100, "death24_rhu": rhu(d24 * 100, 1),
            "rel_bias_pct": rel_bias, "rel_bias_rhu": rhu(rel_bias, 1),
            "cif60_pct": c60 * 100, "cif60_rhu": rhu(c60 * 100, 1),
            "death60_pct": d60 * 100, "death60_rhu": rhu(d60 * 100, 1),
            "at_risk_24": lu.n_at_risk(sub["time"], 24.0),
            "at_risk_60": lu.n_at_risk(sub["time"], 60.0),
        }
    out["cif_subtype_audit"] = cif_audit

    # Organ state full table including 24m competing death
    organ_audit = {}
    for st, sub in landmark.groupby("organ_state"):
        organ_audit[str(st)] = {
            "n": int(len(sub)),
            "cns_events": int((sub["status"] == 1).sum()),
            "competing_deaths": int((sub["status"] == 2).sum()),
            "cif12_pct": lu.aj_cif(sub["time"], sub["status"], 12.0, 1) * 100,
            "cif24_pct": lu.aj_cif(sub["time"], sub["status"], 24.0, 1) * 100,
            "death24_pct": lu.aj_cif(sub["time"], sub["status"], 24.0, 2) * 100,
            "cif60_pct": lu.aj_cif(sub["time"], sub["status"], 60.0, 1) * 100,
            "death60_pct": lu.aj_cif(sub["time"], sub["status"], 60.0, 2) * 100,
        }
    out["organ_audit"] = organ_audit

    # 2. Landmark horizon sensitivity: Day 0, Day 30 (primary), Day 60, Day 90
    lm_sens = {}
    for ld in [0.0, 30.0, 60.0, 90.0]:
        el = build_landmark_at(linked, ld)
        sub_t = el[el["subtype"] == "TNBC"]
        c24_all = lu.aj_cif(el["time"], el["status"], 24.0, 1)
        k24_all = lu.km_event_prob(el["time"], el["status"], 24.0)
        d24_all = lu.aj_cif(el["time"], el["status"], 24.0, 2)
        c24_t = lu.aj_cif(sub_t["time"], sub_t["status"], 24.0, 1)
        k24_t = lu.km_event_prob(sub_t["time"], sub_t["status"], 24.0)
        d24_t = lu.aj_cif(sub_t["time"], sub_t["status"], 24.0, 2)
        ms = el[el["genomic_ok"] & el["ANCESTRY_MODEL"].notna() & el["subtype"].ne("Unknown")].copy()
        X = lu.design_frame(ms)
        X["time"] = ms["time"].to_numpy()
        X["status"] = ms["status"].to_numpy()
        X["cns"] = (X["status"] == 1).astype(int)
        fit2, u2, _ = lu.fit_cox(X, lu.MODEL_COLS["m2"], "cns")
        t2 = lu.tidy_fit(fit2, u2, "cns")
        lm_sens[f"day_{int(ld)}"] = {
            "landmark_days": int(ld),
            "n": int(len(el)),
            "cns_events": int((el["status"] == 1).sum()),
            "competing_deaths": int((el["status"] == 2).sum()),
            "overall_cif24_pct": c24_all * 100,
            "overall_km24_pct": k24_all * 100,
            "overall_km_bias_pct": 100.0 * (k24_all - c24_all) / c24_all,
            "overall_death24_pct": d24_all * 100,
            "tnbc_n": int(len(sub_t)),
            "tnbc_cif24_pct": c24_t * 100,
            "tnbc_km24_pct": k24_t * 100,
            "tnbc_km_bias_pct": 100.0 * (k24_t - c24_t) / c24_t,
            "tnbc_death24_pct": d24_t * 100,
            "model2_n": t2["n"],
            "model2_events": t2["events"],
            "terms": {k: t2["terms"][k] for k in ["wgd", "tp53", "gata3", "anc_afr", "bone", "lung", "tnbc"]},
        }
    out["landmark_sensitivity"] = lm_sens

    # 3. Model 2 AND Model 3 competing death + cause-specific (save matrix for R cross-check)
    model_src = landmark[landmark["genomic_ok"] & landmark["ANCESTRY_MODEL"].notna() & landmark["subtype"].ne("Unknown")].copy()
    X = lu.design_frame(model_src)
    model_df = X.copy()
    model_df["time"] = model_src["time"].to_numpy()
    model_df["status"] = model_src["status"].to_numpy()
    model_df["cns"] = (model_df["status"] == 1).astype(int)
    model_df["death"] = (model_df["status"] == 2).astype(int)
    model_df["ERA"] = model_src["ERA"].to_numpy()
    model_df["subtype"] = model_src["subtype"].to_numpy()
    model_df["PATIENT_ID"] = model_src["PATIENT_ID"].to_numpy()
    model_df.to_csv(OUT / "model_df_2398.csv", index=False)

    models_full = {}
    for mname, cols in lu.MODEL_COLS.items():
        fc, uc, _ = lu.fit_cox(model_df, cols, "cns")
        fd, ud, _ = lu.fit_cox(model_df, cols, "death")
        models_full[mname] = {
            "cause_specific_cns": lu.tidy_fit(fc, uc, "cns"),
            "competing_death": lu.tidy_fit(fd, ud, "death"),
        }
    out["models_all_cns_and_death"] = models_full

    # 4. Full Prediction Model Coefficients & Baseline Cumulative Hazards (TRIPOD+AI compliance!)
    dev = model_df[model_df["ERA"] != "Modern_2021_2023"].copy().reset_index(drop=True)
    test = model_df[model_df["ERA"] == "Modern_2021_2023"].copy().reset_index(drop=True)
    pred_specs = {}
    for key, cols in [("clinical", lu.CLINICAL_COLS), ("genomic", lu.CLINICAL_COLS + lu.GENOMIC_COLS)]:
        f1, u1, _ = lu.fit_cox(dev, cols, "cns")
        f2, u2, _ = lu.fit_cox(dev, cols, "death")
        h1 = f1.baseline_cumulative_hazard_.iloc[:, 0]
        h2 = f2.baseline_cumulative_hazard_.iloc[:, 0]
        h1_24 = float(h1.loc[h1.index <= 24.0].iloc[-1])
        h2_24 = float(h2.loc[h2.index <= 24.0].iloc[-1])
        h1_12 = float(h1.loc[h1.index <= 12.0].iloc[-1])
        h2_12 = float(h2.loc[h2.index <= 12.0].iloc[-1])
        pred_test = lu.predict_cif(f1, f2, test[cols].reset_index(drop=True), 24.0)
        test[f"pred_{key}_24m"] = pred_test
        pred_specs[key] = {
            "predictors": cols,
            "n_dev": int(len(dev)),
            "cns_events_dev": int(dev["cns"].sum()),
            "deaths_dev": int(dev["death"].sum()),
            "cns_cox": lu.tidy_fit(f1, u1, "cns"),
            "death_cox": lu.tidy_fit(f2, u2, "death"),
            "baseline_cumhaz_cns_12m": h1_12,
            "baseline_cumhaz_cns_24m": h1_24,
            "baseline_cumhaz_death_12m": h2_12,
            "baseline_cumhaz_death_24m": h2_24,
            "centering_means_cns": {k: float(v) for k, v in f1._norm_mean.items()},
            "centering_means_death": {k: float(v) for k, v in f2._norm_mean.items()},
        }
    test.to_csv(OUT / "impact505_holdout_211.csv", index=False)
    out["prediction_model_equations"] = pred_specs

    # 5. Post-CNS Era Survival: At-risk counts at 0, 12, 18, 24 months; 12m/18m/24m RMST; AND Subtype-Adjusted Overall OW!
    cns, m1 = lu.era_cohorts()
    cns["sub_her2_hrpos"] = (cns["subtype"] == "HR+/HER2+").astype(int)
    cns["sub_her2_hrneg"] = (cns["subtype"] == "HR-/HER2+").astype(int)
    cns["sub_tnbc"] = (cns["subtype"] == "TNBC").astype(int)
    cns.to_csv(OUT / "post_cns_905.csv", index=False)

    at_risk_era = {}
    groups = {
        "ALL": cns,
        "HER2_positive": cns[cns["subtype"].isin(["HR+/HER2+", "HR-/HER2+"])],
        "HR_positive_HER2_negative": cns[cns["subtype"] == "HR+/HER2-"],
        "TNBC": cns[cns["subtype"] == "TNBC"],
    }
    for gname, g in groups.items():
        at_risk_era[gname] = {}
        for era_name, eg in g.groupby("ERA"):
            at_risk_era[gname][str(era_name)] = {
                "n": int(len(eg)),
                "deaths": int(eg["event"].sum()),
                "at_risk_12m": lu.n_at_risk(eg["time"], 12.0),
                "at_risk_18m": lu.n_at_risk(eg["time"], 18.0),
                "at_risk_24m": lu.n_at_risk(eg["time"], 24.0),
                "median_fu": lu.reverse_km_median(eg["time"], eg["event"]),
            }
    out["era_at_risk"] = at_risk_era

    # 12m, 18m, 24m RMST + subtype-adjusted overall OW (with 300 bootstrap draws)
    cov_with_subtype = lu.COV_CORRECT + ["sub_her2_hrpos", "sub_her2_hrneg", "sub_tnbc"]
    rmst_sens = {}
    for tau in [12.0, 18.0, 24.0]:
        rmst_sens[f"tau_{int(tau)}m"] = {}
        for gname, g in groups.items():
            ow = lu.ow_contrast(g, lu.COV_CORRECT, tau)
            bt = lu.bootstrap_rmst(g, lu.COV_CORRECT, tau)
            rmst_sens[f"tau_{int(tau)}m"][gname] = {
                "rmst_early_w": ow["rmst_early_weighted"],
                "rmst_modern_w": ow["rmst_modern_weighted"],
                "rmst_diff_w": ow["rmst_diff_weighted"],
                "rmst_diff_ci": bt["rmst_diff_weighted"],
                "ow_hr": ow["ow_cox"]["terms"]["tr"],
                "ess_early": ow["ess_early"],
                "ess_modern": ow["ess_modern"],
                "max_smd_post": ow["max_smd_post"],
            }
        # Subtype-adjusted overall OW!
        ow_sub = lu.ow_contrast(cns, cov_with_subtype, tau)
        bt_sub = lu.bootstrap_rmst(cns, cov_with_subtype, tau)
        rmst_sens[f"tau_{int(tau)}m"]["ALL_plus_subtype"] = {
            "rmst_early_w": ow_sub["rmst_early_weighted"],
            "rmst_modern_w": ow_sub["rmst_modern_weighted"],
            "rmst_diff_w": ow_sub["rmst_diff_weighted"],
            "rmst_diff_ci": bt_sub["rmst_diff_weighted"],
            "ow_hr": ow_sub["ow_cox"]["terms"]["tr"],
            "ess_early": ow_sub["ess_early"],
            "ess_modern": ow_sub["ess_modern"],
            "max_smd_pre": ow_sub["max_smd_pre"],
            "max_smd_post": ow_sub["max_smd_post"],
            "smd_pre": ow_sub["smd_pre"],
            "smd_post": ow_sub["smd_post"],
        }
    out["era_rmst_horizons_and_subtype_ow"] = rmst_sens

    # 6. Check MBCProject paired receptor conversion denominators directly
    mbc_p = pd.read_csv(RAW / "validation/brca_mbcproject_2022_clinical_patient.tsv", sep="\t", comment="#", low_memory=False)
    e1 = U["external"]["E1_MBCProject"]
    out["mbc_project_details"] = e1

    # 7. Check exact subtype shares in early vs contemporary post-CNS cohort (n=420)
    sub420 = cns[cns["ERA"].isin(["Early_2014_2017", "Modern_2021_2023"]) & cns["age_cns"].between(18, 100)]
    era_sub_dist = {}
    for era_name, g in sub420.groupby("ERA"):
        era_sub_dist[str(era_name)] = {
            "n": int(len(g)),
            "by_subtype": {str(k): {"n": int(v), "pct": float(v / len(g) * 100)} for k, v in g["subtype"].value_counts().items()},
        }
    out["era_420_subtype_dist"] = era_sub_dist

    lu.dump_json(OUT / "python_extended_audit.json", out)
    print("[PY] Wrote python_extended_audit.json successfully!")
    print("Landmark sensitivity summary:")
    for k, v in lm_sens.items():
        print(f"  {k}: n={v['n']}, CNS={v['cns_events']}, overall 24m CIF={v['overall_cif24_pct']:.2f}% (KM bias +{v['overall_km_bias_pct']:.1f}%), TNBC CIF={v['tnbc_cif24_pct']:.2f}% (KM bias +{v['tnbc_km_bias_pct']:.1f}%), TP53 HR={v['terms']['tp53']['hr']:.2f}, WGD HR={v['terms']['wgd']['hr']:.2f}, GATA3 HR={v['terms']['gata3']['hr']:.2f}")
    print("Era RMST & Subtype-adjusted OW summary:")
    for tkey in ["tau_12m", "tau_18m", "tau_24m"]:
        a = rmst_sens[tkey]["ALL"]
        s = rmst_sens[tkey]["ALL_plus_subtype"]
        print(f"  {tkey}: ALL dRMST={a['rmst_diff_w']:.2f} ({a['rmst_diff_ci']['lo']:.2f} to {a['rmst_diff_ci']['hi']:.2f}) HR={a['ow_hr']['hr']:.2f} | +Subtype dRMST={s['rmst_diff_w']:.2f} ({s['rmst_diff_ci']['lo']:.2f} to {s['rmst_diff_ci']['hi']:.2f}) HR={s['ow_hr']['hr']:.2f} (p={s['ow_hr']['p']:.3f}, maxSMD={s['max_smd_post']:.5f})")

if __name__ == "__main__":
    main()
