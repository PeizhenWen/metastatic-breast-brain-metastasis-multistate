#!/usr/bin/env python3
"""
Primary reanalysis after the eligibility audit.

Estimands
- Surveillance: day-30 landmark from t0 = max(canonical M1, sequencing).
  Patients must be alive, still observed, and free of adjudicated CNS disease.
  Organ covariates are dated on or before the landmark. Whole-genome duplication
  is the exact index-sample call; missing calls are not treated as negative.
- Era: overall survival after CNS metastasis diagnosed following sequencing.
  Overlap weights use baseline covariates only. Unknown prior medication is its
  own category. The 24-month restricted mean is the primary era contrast.
- Prediction: development on IMPACT341/410/468, temporal holdout on IMPACT505.
  Same-sample refits are not reported as external validation.
"""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

BASE = Path(__file__).resolve().parents[2]
RAW = BASE / "_WORK/01_raw_data"
DER = BASE / "_WORK/03_results/derived"
RES = BASE / "_WORK/03_results"
PY = Path("python3")
RSCRIPT = BASE / "_WORK/02_code/07b_finegray_ridge_ph.R"
DPM = 30.4375
LANDMARK_DAYS = 30.0
SEED = 20261214
B_CIF = 500
B_TEMP = 200
B_ERA = 300


def conv(obj):
    if isinstance(obj, dict):
        return {str(k): conv(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [conv(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return conv(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(conv(obj), indent=2), encoding="utf-8")


def is_cns_site(val) -> bool:
    if not isinstance(val, str):
        return False
    t = val.lower()
    return ("brain" in t) or ("cerebell" in t) or ("csf" in t) or ("cerebrospinal" in t)


def aj_cif(time, status, horizon, cause=1) -> float:
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=int)
    n = int(time.size)
    if n == 0:
        return float("nan")
    order = np.argsort(time, kind="mergesort")
    time = time[order]
    status = status[order]
    event = (status > 0) & (time <= horizon) & np.isfinite(time)
    if not np.any(event):
        return 0.0
    uniq = np.unique(time[event])
    left = np.searchsorted(time, uniq, side="left")
    right = np.searchsorted(time, uniq, side="right")
    cif = 0.0
    surv = 1.0
    for i in range(uniq.size):
        a = int(left[i])
        b = int(right[i])
        n_risk = n - a
        if n_risk <= 0:
            break
        slab = status[a:b]
        d1 = int(np.count_nonzero(slab == cause))
        d_any = int(np.count_nonzero(slab > 0))
        if d1:
            cif += surv * (d1 / n_risk)
        if d_any:
            surv *= max(0.0, 1.0 - d_any / n_risk)
    return float(min(max(cif, 0.0), 1.0))


def km_event_prob(time, status, horizon) -> float:
    """1 minus Kaplan-Meier, treating every non-CNS record as censored."""
    time = np.asarray(time, dtype=float)
    event = (np.asarray(status) == 1).astype(int)
    n = int(time.size)
    if n == 0:
        return float("nan")
    order = np.argsort(time, kind="mergesort")
    time = time[order]
    event = event[order]
    surv = 1.0
    i = 0
    while i < n and time[i] <= horizon:
        t = time[i]
        j = i + 1
        while j < n and time[j] == t:
            j += 1
        n_risk = n - i
        d = int(event[i:j].sum())
        if n_risk > 0 and d:
            surv *= max(0.0, 1.0 - d / n_risk)
        i = j
    return float(1.0 - surv)


def n_at_risk(time, horizon) -> int:
    return int(np.sum(np.asarray(time) >= horizon - 1e-9))


def _H_at(index, values, query, inclusive: bool) -> np.ndarray:
    side = "right" if inclusive else "left"
    idx = np.searchsorted(index, query, side=side) - 1
    out = np.zeros(query.shape[0], dtype=float)
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    return out


def predict_cif(fit_cns: CoxPHFitter, fit_death: CoxPHFitter, X: pd.DataFrame, horizon: float) -> np.ndarray:
    ph1 = np.asarray(fit_cns.predict_partial_hazard(X), dtype=float).reshape(-1)
    ph2 = np.asarray(fit_death.predict_partial_hazard(X), dtype=float).reshape(-1)
    h1 = fit_cns.baseline_cumulative_hazard_.iloc[:, 0]
    h2 = fit_death.baseline_cumulative_hazard_.iloc[:, 0]
    t1 = h1.index.to_numpy(dtype=float)
    t2 = h2.index.to_numpy(dtype=float)
    v1 = h1.to_numpy(dtype=float)
    v2 = h2.to_numpy(dtype=float)
    times = np.unique(np.concatenate([t1, t2]))
    times = times[(times > 0) & (times <= horizon)]
    if times.size == 0:
        return np.zeros(len(X), dtype=float)
    h1_after = _H_at(t1, v1, times, True)
    h1_before = _H_at(t1, v1, times, False)
    h2_after = _H_at(t2, v2, times, True)
    h2_before = _H_at(t2, v2, times, False)
    dh1 = np.clip(h1_after - h1_before, 0, None)
    ht = h1_before[None, :] * ph1[:, None] + h2_before[None, :] * ph2[:, None]
    inc = np.exp(-ht) * (dh1[None, :] * ph1[:, None])
    return np.clip(inc.sum(axis=1), 0, 1)


def self_test_cif_predictor() -> None:
    rng = np.random.default_rng(0)
    n = 14000
    x = rng.integers(0, 2, n).astype(float)
    lam1 = 0.03 * np.exp(0.7 * x)
    lam2 = 0.02
    t1 = rng.exponential(1.0 / lam1)
    t2 = rng.exponential(1.0 / lam2, n)
    tc = rng.exponential(1.0 / 0.004, n)
    t_event = np.minimum(t1, t2)
    status = np.where(t1 <= t2, 1, 2).astype(int)
    observed = tc < t_event
    time = np.where(observed, tc, t_event)
    status = np.where(observed, 0, status)
    df = pd.DataFrame({"time": time, "cns": (status == 1).astype(int), "death": (status == 2).astype(int), "x": x})
    f1 = CoxPHFitter().fit(df[["time", "cns", "x"]], "time", "cns", show_progress=False)
    f2 = CoxPHFitter().fit(df[["time", "death", "x"]], "time", "death", show_progress=False)
    horizon = 18.0
    pred = predict_cif(f1, f2, pd.DataFrame({"x": [0.0, 1.0]}), horizon)
    theory = []
    for xv in (0.0, 1.0):
        l1 = 0.03 * math.exp(0.7 * xv)
        l2 = 0.02
        theory.append((l1 / (l1 + l2)) * (1.0 - math.exp(-(l1 + l2) * horizon)))
    err = max(abs(pred[0] - theory[0]), abs(pred[1] - theory[1]))
    print(f"[SELF-TEST] CIF predictor abs error {err:.4f} (pred {pred[0]:.3f}/{pred[1]:.3f}, theory {theory[0]:.3f}/{theory[1]:.3f})")
    if err > 0.03:
        raise SystemExit("CIF predictor failed the competing-risk simulation check.")


def fit_cox(df: pd.DataFrame, cols: list[str], event_col: str, duration="time", entry=None, cluster=None, penalizer=0.0):
    cols = [c for c in cols if c in df.columns and df[c].nunique(dropna=True) > 1]
    need = cols + [duration, event_col]
    if entry:
        need.append(entry)
    if cluster:
        need.append(cluster)
    use = df[need].replace([np.inf, -np.inf], np.nan).dropna().copy().reset_index(drop=True)
    if use[event_col].sum() < 5 or len(use) < 30:
        return None, use, cols
    cph = CoxPHFitter(penalizer=penalizer)
    kwargs = dict(duration_col=duration, event_col=event_col, show_progress=False)
    if entry:
        kwargs["entry_col"] = entry
    try:
        if cluster:
            cph.fit(use, cluster_col=cluster, **kwargs)
        else:
            cph.fit(use, **kwargs)
    except Exception as exc:
        print(f"  [cox warn] {exc}")
        return None, use, cols
    return cph, use, cols


def tidy_fit(cph: CoxPHFitter, data: pd.DataFrame, event_col: str) -> dict:
    terms = {}
    for name, row in cph.summary.iterrows():
        terms[str(name)] = {
            "coef": float(row["coef"]),
            "hr": float(row["exp(coef)"]),
            "lo": float(row["exp(coef) lower 95%"]),
            "hi": float(row["exp(coef) upper 95%"]),
            "p": float(row["p"]),
        }
    return {
        "n": int(len(data)),
        "events": int(data[event_col].sum()),
        "concordance": float(cph.concordance_index_),
        "terms": terms,
    }


def term(fit_dict, name):
    if not fit_dict or name not in fit_dict.get("terms", {}):
        return None
    return fit_dict["terms"][name]


def censoring_g(time, status, eval_t):
    km = KaplanMeierFitter()
    km.fit(time, event_observed=(np.asarray(status) == 0).astype(int))
    eval_t = np.maximum(np.asarray(eval_t, dtype=float) - 1e-4, 0)
    g = np.array([float(km.predict(t)) for t in eval_t], dtype=float)
    return np.clip(g, 0.05, 1.0)


def auc_weighted(y, p, w) -> float:
    mask = np.asarray(w) > 0
    y = np.asarray(y)[mask]
    p = np.asarray(p)[mask]
    wt = np.asarray(w)[mask]
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    num = 0.0
    den = 0.0
    for i in pos:
        cmp = (p[i] > p[neg]).astype(float) + 0.5 * (p[i] == p[neg]).astype(float)
        num += wt[i] * np.sum(wt[neg] * cmp)
        den += wt[i] * np.sum(wt[neg])
    return float(num / den) if den > 0 else float("nan")


def calibration_logit(y, p, w) -> dict:
    mask = np.asarray(w) > 0
    y = np.asarray(y, dtype=float)[mask]
    p = np.clip(np.asarray(p, dtype=float)[mask], 1e-4, 1 - 1e-4)
    wt = np.asarray(w, dtype=float)[mask]
    if y.size < 20 or y.sum() < 5:
        return {"cal_slope": None, "cal_intercept": None, "obs": None, "exp": None}
    lp = np.log(p / (1.0 - p))
    obs = float(np.sum(wt * y) / np.sum(wt))
    exp = float(np.sum(wt * p) / np.sum(wt))
    try:
        glm = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial(), freq_weights=wt).fit()
        intercept = float(glm.params[0])
        slope = float(glm.params[1])
    except Exception:
        intercept, slope = None, None
    return {"cal_slope": slope, "cal_intercept": intercept, "obs": obs, "exp": exp, "oe": (obs / exp) if exp else None}


def decision_rows(y, p, w, thresholds) -> list:
    mask = np.asarray(w) > 0
    y = np.asarray(y, dtype=float)[mask]
    p = np.asarray(p, dtype=float)[mask]
    wt = np.asarray(w, dtype=float)[mask]
    wtot = float(wt.sum())
    prev = float(np.sum(wt * y) / wtot)
    rows = []
    for pt in thresholds:
        odds = pt / (1.0 - pt)
        nb_all = prev - (1.0 - prev) * odds
        sel = p >= pt
        tp = float(np.sum(wt[sel & (y == 1)]) / wtot)
        fp = float(np.sum(wt[sel & (y == 0)]) / wtot)
        rows.append({
            "threshold": float(pt),
            "nb_model": float(tp - fp * odds),
            "nb_all": float(nb_all),
            "nb_none": 0.0,
            "pct_selected": float(wt[sel].sum() / wtot * 100.0),
        })
    return rows


def eval_at_horizon(time, status, pred, horizon) -> dict:
    time = np.asarray(time, dtype=float)
    status = np.asarray(status, dtype=int)
    g_case = censoring_g(time, status, np.minimum(time, horizon))
    y_cns = ((status == 1) & (time <= horizon)).astype(float)
    # Cumulative/dynamic: controls are still free of CNS at the horizon; competing deaths drop out.
    w_cd = np.zeros(len(time))
    case = (status == 1) & (time <= horizon)
    control = time > horizon
    w_cd[case] = 1.0 / g_case[case]
    g_tau = censoring_g(time, status, np.full(len(time), horizon))
    w_cd[control] = 1.0 / g_tau[control]
    # Decision indicator: competing death before the horizon is a non-event.
    known = ((status > 0) & (time <= horizon)) | (time >= horizon)
    g_dec = np.where(time >= horizon, g_tau, g_case)
    w_dec = np.where(known, 1.0 / g_dec, 0.0)
    out = {
        "auc_cumulative_dynamic": auc_weighted(y_cns, pred, w_cd),
        "auc_decision_indicator": auc_weighted(y_cns, pred, w_dec),
        "observed_cif_aj": aj_cif(time, status, horizon, cause=1),
        "observed_competing_death_aj": aj_cif(time, status, horizon, cause=2),
        "n": int(len(time)),
        "n_known_decision": int((w_dec > 0).sum()),
        "cns_by_horizon": int(y_cns.sum()),
        "controls_alive": int(control.sum()),
        "competing_deaths_by_horizon": int(((status == 2) & (time <= horizon)).sum()),
    }
    out["calibration_cif"] = calibration_logit(y_cns, pred, w_dec)
    out["calibration_cd"] = calibration_logit(y_cns, pred, w_cd)
    out["weights_cd"] = w_cd
    out["weights_decision"] = w_dec
    out["y"] = y_cns
    return out


def rmst_km(time, event, tau, weights=None) -> float:
    km = KaplanMeierFitter()
    km.fit(time, event_observed=event, weights=weights)
    sf = km.survival_function_
    times = sf.index.to_numpy(dtype=float)
    surv = sf.iloc[:, 0].to_numpy(dtype=float)
    if times.size == 0:
        return float("nan")
    if times[0] > 0:
        times = np.insert(times, 0, 0.0)
        surv = np.insert(surv, 0, 1.0)
    area = 0.0
    for i in range(len(times)):
        t0 = times[i]
        if t0 >= tau:
            break
        t1 = times[i + 1] if i + 1 < len(times) else tau
        t1 = min(t1, tau)
        area += float(surv[i]) * (t1 - t0)
    return float(area)


def fit_ps(y, X: pd.DataFrame) -> np.ndarray:
    Xn = X.astype(float)
    keep = [c for c in Xn.columns if Xn[c].nunique() > 1]
    Xn = Xn[keep]
    try:
        fit = sm.Logit(y, sm.add_constant(Xn, has_constant="add")).fit(disp=False, maxiter=200)
        ps = np.asarray(fit.predict(), dtype=float)
    except Exception:
        clf = LogisticRegression(C=1.0, max_iter=800)
        clf.fit(Xn, y)
        ps = clf.predict_proba(Xn)[:, 1]
    return np.clip(ps, 1e-4, 1 - 1e-4)


def weighted_smd(x, tr, w) -> float:
    x = np.asarray(x, dtype=float)
    tr = np.asarray(tr, dtype=int)
    w = np.asarray(w, dtype=float)

    def mv(mask):
        ww = w[mask]
        xx = x[mask]
        sw = ww.sum()
        if sw <= 0:
            return 0.0, 0.0
        m = np.sum(ww * xx) / sw
        v = np.sum(ww * (xx - m) ** 2) / sw
        return m, v

    m1, v1 = mv(tr == 1)
    m0, v0 = mv(tr == 0)
    return float(abs(m1 - m0) / math.sqrt((v1 + v0) / 2.0 + 1e-12))


def ess(w) -> float:
    w = np.asarray(w, dtype=float)
    return float((w.sum() ** 2) / np.sum(w ** 2)) if np.sum(w ** 2) > 0 else 0.0


def quantile_ci(vals) -> dict:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {"n_boot": 0, "lo": None, "hi": None}
    lo, hi = np.quantile(arr, [0.025, 0.975])
    return {"n_boot": int(arr.size), "lo": float(lo), "hi": float(hi)}


def subtype_of(hr, her2) -> str:
    if hr == "Yes" and her2 == "No":
        return "HR+/HER2-"
    if hr == "Yes" and her2 == "Yes":
        return "HR+/HER2+"
    if hr == "No" and her2 == "Yes":
        return "HR-/HER2+"
    if hr == "No" and her2 == "No":
        return "TNBC"
    return "Unknown"


def prior_cat(val) -> str:
    if val == "Prior medications to MSK":
        return "Prior"
    if val == "No prior medications":
        return "None"
    return "Unknown"


def prepare_base() -> pd.DataFrame:
    linked = pd.read_csv(DER / "msk_linked_4567.csv", low_memory=False)
    linked["subtype"] = [subtype_of(h, z) for h, z in zip(linked["HR"], linked["HER2"])]
    linked["prior_cat"] = linked["PRIOR_MED_TO_MSK"].map(prior_cat)
    linked["age_seq"] = pd.to_numeric(linked["AGE_AT_SEQ_EST"], errors="coerce")
    linked["cns_index_site"] = linked["METASTATIC_SITE"].map(is_cns_site)
    linked["wgd_exact"] = np.where(linked["WGD_EXACT_SAMPLE_MATCH"] == 1, pd.to_numeric(linked["WGD_INDEX"], errors="coerce"), np.nan)
    linked["FGA"] = pd.to_numeric(linked["FGA"], errors="coerce")
    return linked


def outcome_from_landmark(df: pd.DataFrame, t_cns_col="T_CNS_ADJ") -> pd.DataFrame:
    out = df.copy()
    t_land = out["T_LAND"].to_numpy(dtype=float)
    os_days = out["OS_DAYS"].to_numpy(dtype=float)
    os_event = out["OS_EVENT"].to_numpy(dtype=int)
    t_cns = out[t_cns_col].to_numpy(dtype=float)
    time = np.empty(len(out))
    status = np.empty(len(out), dtype=int)
    for i in range(len(out)):
        cns = t_cns[i]
        death_or_censor = os_days[i]
        cns_ok = np.isfinite(cns) and cns > t_land[i] and cns <= death_or_censor + 1
        if cns_ok:
            time[i] = (cns - t_land[i]) / DPM
            status[i] = 1
        else:
            time[i] = (death_or_censor - t_land[i]) / DPM
            status[i] = 2 if os_event[i] == 1 else 0
    out["time"] = time
    out["status"] = status
    return out


def build_landmark(linked: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    m1 = linked[linked["T_M1"].notna()].copy()
    m1["T0"] = np.maximum(m1["T_M1"].to_numpy(dtype=float), 0.0)
    m1["T_LAND"] = m1["T0"] + LANDMARK_DAYS
    adj = m1["T_CNS"].to_numpy(dtype=float)
    cns_site = m1["cns_index_site"].to_numpy(dtype=bool)
    # Index CNS tissue was sequenced at day 0, so CNS disease is present by the landmark.
    adj = np.where(cns_site & ~np.isfinite(adj), 0.0, adj)
    adj = np.where(cns_site & np.isfinite(adj) & (adj > 0), 0.0, adj)
    m1["T_CNS_ADJ"] = adj
    undated = (m1["CNS_BRAIN"] == "Yes") & m1["T_CNS"].isna() & ~m1["cns_index_site"]
    cns_by_land = m1["T_CNS_ADJ"].notna() & (m1["T_CNS_ADJ"] <= m1["T_LAND"])
    not_observed = ~np.isfinite(m1["OS_DAYS"].to_numpy(dtype=float)) | (m1["OS_DAYS"] <= m1["T_LAND"])
    # Mutually exclusive waterfall.
    reason = np.full(len(m1), "eligible", dtype=object)
    reason[undated.to_numpy()] = "undated_cns_flag"
    reason[(reason == "eligible") & cns_by_land.to_numpy()] = "cns_by_landmark"
    reason[(reason == "eligible") & not_observed.to_numpy()] = "not_observed_past_landmark"
    m1["exclude_reason"] = reason
    elig = m1[m1["exclude_reason"] == "eligible"].copy()
    elig = outcome_from_landmark(elig)
    same_day_after_landmark_n = int((elig["time"] <= 0.01).sum())
    elig = elig[elig["time"] > 0.01].copy()
    # Pre-landmark organs. No forward window.
    for src, dest in [
        ("T_BONE", "bone"), ("T_LIVER", "liver"), ("T_LUNG", "lung"), ("T_PLEURA", "pleura"),
        ("T_ADRENAL", "adrenal"), ("T_INTRAAB", "intraab"), ("T_VISC", "visceral"),
    ]:
        elig[dest] = (elig[src].notna() & (elig[src] <= elig["T_LAND"])).astype(int)
    elig["n_organs"] = elig[["bone", "liver", "lung", "pleura", "adrenal", "intraab"]].sum(axis=1)
    elig["organ_state"] = np.where(
        (elig["visceral"] == 0) & (elig["bone"] == 1), "Bone_only",
        np.where((elig["liver"] == 1) & (elig["lung"] == 1), "Liver_and_lung",
                 np.where(elig["lung"] == 1, "Lung",
                          np.where(elig["liver"] == 1, "Liver", "Other"))),
    )
    elig["age_ok"] = elig["age_seq"].between(18, 100)
    elig["genomic_ok"] = elig["wgd_exact"].notna() & elig["FGA"].notna() & elig["age_ok"] & elig["subtype"].ne("Unknown")
    elig["tier"] = np.where(
        elig["wgd_exact"].isna(), "WGD_unknown",
        np.where((elig["wgd_exact"] == 0) & (elig["MUT_TP53"] == 0), "Double_negative",
                 np.where((elig["wgd_exact"] == 1) & (elig["MUT_TP53"] == 1), "WGD_and_TP53", "Single_hit")),
    )
    flow = {
        "linked_n": int(len(linked)),
        "canonical_m1_n": int(len(m1)),
        "undated_cns_flag_n": int((reason == "undated_cns_flag").sum()),
        "cns_by_landmark_n": int((reason == "cns_by_landmark").sum()),
        "cns_by_landmark_index_site_n": int(((reason == "cns_by_landmark") & m1["cns_index_site"].to_numpy()).sum()),
        "not_observed_past_landmark_n": int((reason == "not_observed_past_landmark").sum()),
        "same_day_followup_after_landmark_n": same_day_after_landmark_n,
        "landmark_n": int(len(elig)),
        "landmark_cns_events": int((elig["status"] == 1).sum()),
        "landmark_competing_deaths": int((elig["status"] == 2).sum()),
        "landmark_censored": int((elig["status"] == 0).sum()),
        "landmark_genomic_complete_n": int(elig["genomic_ok"].sum()),
        "landmark_genomic_complete_events": int(((elig["genomic_ok"]) & (elig["status"] == 1)).sum()),
    }
    return elig, flow


def incident_clock_audit(linked: pd.DataFrame) -> dict:
    """Isolate the asymmetric 30-day exclusion on the metastatic-diagnosis clock."""
    inc = linked[linked["T_M1"].notna() & (linked["T_M1"] > 0)].copy()
    origin = inc["T_M1"].to_numpy(dtype=float)
    t_cns = inc["T_CNS"].to_numpy(dtype=float)
    os_days = inc["OS_DAYS"].to_numpy(dtype=float)
    prevalent = np.isfinite(t_cns) & (t_cns <= origin)
    within30 = np.isfinite(t_cns) & (t_cns > origin) & (t_cns <= origin + LANDMARK_DAYS)
    no_cns_by_30 = ~np.isfinite(t_cns) | (t_cns > origin + LANDMARK_DAYS)
    early_death = no_cns_by_30 & (inc["OS_EVENT"].to_numpy() == 1) & (os_days > origin) & (os_days <= origin + LANDMARK_DAYS)
    early_censor = no_cns_by_30 & (inc["OS_EVENT"].to_numpy() == 0) & (os_days > origin) & (os_days <= origin + LANDMARK_DAYS)

    def cif_rule(drop_within30: bool) -> dict:
        keep = ~prevalent
        if drop_within30:
            keep &= ~within30
        keep &= os_days > origin + 0.5
        sub = inc.loc[keep].copy()
        o = sub["T_M1"].to_numpy(dtype=float)
        cns = sub["T_CNS"].to_numpy(dtype=float)
        osd = sub["OS_DAYS"].to_numpy(dtype=float)
        ev = sub["OS_EVENT"].to_numpy(dtype=int)
        time = np.empty(len(sub))
        status = np.empty(len(sub), dtype=int)
        for i in range(len(sub)):
            cns_ok = np.isfinite(cns[i]) and cns[i] > o[i] and cns[i] <= osd[i] + 1
            if cns_ok:
                time[i] = (cns[i] - o[i]) / DPM
                status[i] = 1
            else:
                time[i] = (osd[i] - o[i]) / DPM
                status[i] = 2 if ev[i] == 1 else 0
        ok = time > 0.01
        time, status = time[ok], status[ok]
        return {
            "n": int(ok.sum()),
            "cns_events": int((status == 1).sum()),
            "deaths": int((status == 2).sum()),
            "cif12": aj_cif(time, status, 12.0),
            "cif24": aj_cif(time, status, 24.0),
        }

    restored = cif_rule(False)
    asymmetric = cif_rule(True)
    return {
        "incident_m1_n": int(len(inc)),
        "prevalent_cns_at_m1_n": int(prevalent.sum()),
        "cns_in_days_1_to_30_n": int(within30.sum()),
        "early_death_without_cns_retained_by_asymmetric_rule_n": int(early_death.sum()),
        "early_censor_without_cns_retained_by_asymmetric_rule_n": int(early_censor.sum()),
        "restored_including_day_1_to_30_cns": restored,
        "asymmetric_excluding_day_1_to_30_cns": asymmetric,
        "cif12_absolute_difference": restored["cif12"] - asymmetric["cif12"],
    }


def legacy_predictor_audit(linked: pd.DataFrame) -> dict:
    surv = pd.read_csv(DER / "msk_m1_surveillance_lt.csv", low_memory=False)
    entry = surv["T_ENTRY_ABS"]
    post = pd.Series(False, index=surv.index)
    for col in ["T_BONE", "T_LIVER", "T_LUNG", "T_PLEURA", "T_ADRENAL", "T_INTRAAB", "T_VISC"]:
        if col in surv.columns:
            post = post | (surv[col].notna() & (surv[col] > entry) & (surv[col] <= entry + 14))
    site = surv["METASTATIC_SITE"].map(is_cns_site) if "METASTATIC_SITE" in surv.columns else pd.Series(False, index=surv.index)
    undated = (surv["CNS_BRAIN"] == "Yes") & surv["T_CNS"].isna()
    nonexact = surv["WGD_EXACT_SAMPLE_MATCH"] != 1
    missing_wgd = surv["WGD_INDEX"].isna() | nonexact
    hr = surv["SUBTYPE"] == "HR+/HER2-"
    called_negative = hr & (surv["MUT_TP53"] == 0) & missing_wgd
    return {
        "legacy_surveillance_n": int(len(surv)),
        "legacy_organ_dated_in_14d_after_entry_n": int(post.sum()),
        "legacy_index_cns_site_n": int(site.sum()),
        "legacy_undated_cns_flag_n": int(undated.sum()),
        "legacy_nonexact_or_missing_wgd_n": int(missing_wgd.sum()),
        "legacy_hr_positive_tp53wt_missing_wgd_called_double_negative_if_zero_filled_n": int(called_negative.sum()),
        "linked_wgd_missing_or_nonexact_n": int((linked["wgd_exact"].isna()).sum()),
        "linked_exact_wgd_n": int(linked["wgd_exact"].notna().sum()),
    }


def design_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["age10"] = (df["age_seq"] - 55.0) / 10.0
    out["her2_hrpos"] = (df["subtype"] == "HR+/HER2+").astype(int)
    out["her2_hrneg"] = (df["subtype"] == "HR-/HER2+").astype(int)
    out["tnbc"] = (df["subtype"] == "TNBC").astype(int)
    out["lung"] = df["lung"].astype(int)
    out["liver"] = df["liver"].astype(int)
    out["bone"] = df["bone"].astype(int)
    anc = df["ANCESTRY_MODEL"].astype(str)
    out["anc_afr"] = (anc == "AFR").astype(int)
    out["anc_eas"] = (anc == "EAS").astype(int)
    out["anc_sas"] = (anc == "SAS").astype(int)
    out["anc_asj"] = (anc == "ASJ-EUR").astype(int)
    out["anc_adm"] = (anc == "ADMIX_OTHER").astype(int)
    out["wgd"] = df["wgd_exact"].astype(float)
    out["tp53"] = df["MUT_TP53"].astype(int)
    out["gata3"] = df["MUT_GATA3"].astype(int)
    out["pik3ca"] = df["MUT_PIK3CA"].astype(int)
    med = float(df["FGA"].median())
    if med > 1.5:
        out["fga10"] = df["FGA"] / 10.0
        fga_note = "per_10_percentage_points"
    else:
        out["fga10"] = df["FGA"] * 10.0
        fga_note = "per_0.10_genome_fraction"
    out.attrs["fga_note"] = fga_note
    return out


CLINICAL_COLS = ["age10", "her2_hrpos", "her2_hrneg", "tnbc", "lung", "liver", "bone"]
ANCESTRY_COLS = ["anc_afr", "anc_eas", "anc_sas", "anc_asj", "anc_adm"]
GENOMIC_COLS = ["wgd", "tp53", "gata3", "pik3ca", "fga10"]
MODEL_COLS = {
    "m0": ANCESTRY_COLS,
    "m1": ANCESTRY_COLS + CLINICAL_COLS,
    "m2": ANCESTRY_COLS + CLINICAL_COLS + ["wgd", "tp53", "gata3", "pik3ca"],
    "m3": ANCESTRY_COLS + CLINICAL_COLS + GENOMIC_COLS,
}


def nested_models(model_df: pd.DataFrame) -> dict:
    base = model_df.copy()
    base["cns"] = (base["status"] == 1).astype(int)
    base["death"] = (base["status"] == 2).astype(int)
    out = {"n": int(len(base)), "cns_events": int(base["cns"].sum()), "deaths": int(base["death"].sum())}
    fits = {}
    for name, cols in MODEL_COLS.items():
        fit, used, used_cols = fit_cox(base, cols, "cns")
        fits[name] = tidy_fit(fit, used, "cns") if fit is not None else None
        print(f"  [model {name}] n={0 if fits[name] is None else fits[name]['n']} events={0 if fits[name] is None else fits[name]['events']}")
    out["cause_specific"] = fits
    # Piecewise cause-specific hazards for the clinical-genomic model, split at 12 months.
    cols = MODEL_COLS["m2"]
    early = base.copy()
    early_event = np.where(early["time"] <= 12, early["cns"], 0)
    early_time = np.minimum(early["time"], 12.0)
    early["time_pw"] = early_time
    early["ev_pw"] = early_event
    early = early[early["time_pw"] > 0.01]
    fit_e, used_e, _ = fit_cox(early, cols, "ev_pw", duration="time_pw")
    late = base[base["time"] > 12].copy()
    late["time_pw"] = late["time"] - 12.0
    late["ev_pw"] = late["cns"]
    fit_l, used_l, _ = fit_cox(late, cols, "ev_pw", duration="time_pw")
    out["piecewise_m2"] = {
        "months_0_to_12": tidy_fit(fit_e, used_e, "ev_pw") if fit_e is not None else None,
        "months_after_12": tidy_fit(fit_l, used_l, "ev_pw") if fit_l is not None else None,
    }
    death_fit, death_used, _ = fit_cox(base, MODEL_COLS["m2"], "death")
    out["competing_death_m2"] = tidy_fit(death_fit, death_used, "death") if death_fit is not None else None
    out["_frame"] = base
    return out


def prediction_block(model_df: pd.DataFrame) -> dict:
    df = model_df.copy().reset_index(drop=True)
    df["cns"] = (df["status"] == 1).astype(int)
    df["death"] = (df["status"] == 2).astype(int)
    dev = df[df["ERA"] != "Modern_2021_2023"].copy()
    test = df[df["ERA"] == "Modern_2021_2023"].copy()
    print(f"  [predict] development n={len(dev)} events={int(dev.cns.sum())}; IMPACT505 n={len(test)} events={int(test.cns.sum())}")

    def pack(fit1, fit2, frame, cols):
        X = frame[cols].reset_index(drop=True)
        return predict_cif(fit1, fit2, X, 24.0)

    def fit_pair(frame, cols):
        f1, u1, c1 = fit_cox(frame, cols, "cns")
        f2, _, _ = fit_cox(frame, cols, "death")
        if f1 is None or f2 is None:
            return None, None
        return f1, f2

    # Out-of-fold development performance.
    oof = {k: np.full(len(dev), np.nan) for k in ["clinical", "genomic"]}
    dev = dev.reset_index(drop=True)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr_ix, te_ix in kf.split(dev):
        tr, te = dev.iloc[tr_ix], dev.iloc[te_ix]
        for key, cols in [("clinical", CLINICAL_COLS), ("genomic", CLINICAL_COLS + GENOMIC_COLS)]:
            f1, f2 = fit_pair(tr, cols)
            if f1 is None:
                continue
            oof[key][te_ix] = pack(f1, f2, te, cols)
    dev_eval = {}
    for key in ["clinical", "genomic"]:
        ok = np.isfinite(oof[key])
        ev = eval_at_horizon(dev.loc[ok, "time"].to_numpy(), dev.loc[ok, "status"].to_numpy(), oof[key][ok], 24.0)
        ev.pop("weights_cd")
        ev.pop("weights_decision")
        ev.pop("y")
        dev_eval[key] = ev

    # Temporal holdout, full refit.
    temporal = {"n_development": int(len(dev)), "n_test": int(len(test)), "test_cns_events": int(test["cns"].sum())}
    preds = {}
    fits = {}
    for key, cols in [("clinical", CLINICAL_COLS), ("genomic", CLINICAL_COLS + GENOMIC_COLS)]:
        f1, f2 = fit_pair(dev, cols)
        fits[key] = (f1, f2, cols)
        if f1 is None:
            continue
        pred = pack(f1, f2, test, cols)
        preds[key] = pred
        ev = eval_at_horizon(test["time"].to_numpy(), test["status"].to_numpy(), pred, 24.0)
        y, w = ev.pop("y"), ev.pop("weights_decision")
        ev.pop("weights_cd")
        ev["dca"] = decision_rows(y, pred, w, [round(x, 2) for x in np.arange(0.05, 0.41, 0.01)])
        # Quintile calibration on all holdout patients using competing-risk IPCW decision weights
        # (retaining competing deaths before 24 months as non-events, matching predicted 24-month CIF).
        cal_df = pd.DataFrame({
            "p": pred,
            "time": test["time"].to_numpy(dtype=float),
            "status": test["status"].to_numpy(dtype=int),
            "y": y,
            "w": w,
        })
        try:
            cal_df["bin"] = pd.qcut(cal_df["p"], q=min(5, cal_df["p"].nunique()), duplicates="drop")
            bins = []
            for _, g in cal_df.groupby("bin", observed=True):
                gk = g[g["w"] > 0]
                w_arr = gk["w"].to_numpy(dtype=float)
                y_arr = gk["y"].to_numpy(dtype=float)
                p_hat = float(np.average(y_arr, weights=w_arr))
                ess_bin = float((w_arr.sum() ** 2) / np.sum(w_arr ** 2)) if np.sum(w_arr ** 2) > 0 else float(len(gk))
                se_bin = math.sqrt(max(p_hat * (1.0 - p_hat), 1e-6) / max(ess_bin, 1.0))
                bins.append({
                    "n": int(len(g)),
                    "n_known": int(len(gk)),
                    "events": int(y_arr.sum()),
                    "competing_deaths": int(((g["status"] == 2) & (g["time"] <= 24.0)).sum()),
                    "pred": float(np.average(gk["p"], weights=w_arr)),
                    "pred_all": float(g["p"].mean()),
                    "obs": p_hat,
                    "obs_aj": aj_cif(g["time"], g["status"], 24.0, cause=1),
                    "obs_lo": float(max(0.0, p_hat - 1.96 * se_bin)),
                    "obs_hi": float(min(1.0, p_hat + 1.96 * se_bin)),
                })
            ev["calibration_bins"] = bins
        except Exception:
            ev["calibration_bins"] = []
        temporal[key] = ev

    if "clinical" in preds and "genomic" in preds:
        temporal["delta_auc_cumulative_dynamic"] = float(
            temporal["genomic"]["auc_cumulative_dynamic"] - temporal["clinical"]["auc_cumulative_dynamic"]
        )
        temporal["delta_auc_decision_indicator"] = float(
            temporal["genomic"]["auc_decision_indicator"] - temporal["clinical"]["auc_decision_indicator"]
        )
        # Paired net-benefit difference on the decision scale.
        ev_c = eval_at_horizon(test["time"].to_numpy(), test["status"].to_numpy(), preds["clinical"], 24.0)
        ev_g = eval_at_horizon(test["time"].to_numpy(), test["status"].to_numpy(), preds["genomic"], 24.0)
        dca_c = {r["threshold"]: r for r in decision_rows(ev_c["y"], preds["clinical"], ev_c["weights_decision"], [0.10, 0.15, 0.20, 0.25])}
        dca_g = {r["threshold"]: r for r in decision_rows(ev_g["y"], preds["genomic"], ev_g["weights_decision"], [0.10, 0.15, 0.20, 0.25])}
        temporal["delta_nb"] = {
            f"{thr:.2f}": float(dca_g[thr]["nb_model"] - dca_c[thr]["nb_model"]) for thr in dca_c
        }

    # Joint bootstrap resampling both development (model refit) and IMPACT505 holdout patients
    # to capture both fitting variance and finite-sample holdout uncertainty.
    test_rs = test.reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    boot_keys = [
        "auc_clinical", "auc_genomic", "delta_auc",
        "auc_dec_clinical", "auc_dec_genomic", "delta_auc_dec",
        "slope_clinical", "slope_genomic", "oe_clinical", "oe_genomic",
        "dnb_0.15", "dnb_0.20",
    ]
    boot_joint = {k: [] for k in boot_keys}
    boot_dev_only = {k: [] for k in boot_keys}
    dev_ix = dev.index.to_numpy()
    test_ix = test_rs.index.to_numpy()
    t0 = time.time()
    for b in range(B_TEMP):
        take_d = rng.choice(dev_ix, size=len(dev_ix), replace=True)
        take_t = rng.choice(test_ix, size=len(test_ix), replace=True)
        sample_d = dev.loc[take_d]
        sample_t = test_rs.loc[take_t].reset_index(drop=True)
        ok = True
        pred_fix, pred_jnt = {}, {}
        for key, cols in [("clinical", CLINICAL_COLS), ("genomic", CLINICAL_COLS + GENOMIC_COLS)]:
            f1, f2 = fit_pair(sample_d, cols)
            if f1 is None:
                ok = False
                break
            pred_fix[key] = pack(f1, f2, test_rs, cols)
            pred_jnt[key] = pack(f1, f2, sample_t, cols)
        if not ok:
            continue
        for target_df, p_dict, store in (
            (sample_t, pred_jnt, boot_joint),
            (test_rs, pred_fix, boot_dev_only),
        ):
            ev_c = eval_at_horizon(target_df["time"].to_numpy(), target_df["status"].to_numpy(), p_dict["clinical"], 24.0)
            ev_g = eval_at_horizon(target_df["time"].to_numpy(), target_df["status"].to_numpy(), p_dict["genomic"], 24.0)
            store["auc_clinical"].append(ev_c["auc_cumulative_dynamic"])
            store["auc_genomic"].append(ev_g["auc_cumulative_dynamic"])
            store["delta_auc"].append(ev_g["auc_cumulative_dynamic"] - ev_c["auc_cumulative_dynamic"])
            store["auc_dec_clinical"].append(ev_c["auc_decision_indicator"])
            store["auc_dec_genomic"].append(ev_g["auc_decision_indicator"])
            store["delta_auc_dec"].append(ev_g["auc_decision_indicator"] - ev_c["auc_decision_indicator"])
            store["slope_clinical"].append(ev_c["calibration_cif"]["cal_slope"])
            store["slope_genomic"].append(ev_g["calibration_cif"]["cal_slope"])
            store["oe_clinical"].append(ev_c["calibration_cif"]["oe"])
            store["oe_genomic"].append(ev_g["calibration_cif"]["oe"])
            dc = {r["threshold"]: r["nb_model"] for r in decision_rows(ev_c["y"], p_dict["clinical"], ev_c["weights_decision"], [0.15, 0.20])}
            dg = {r["threshold"]: r["nb_model"] for r in decision_rows(ev_g["y"], p_dict["genomic"], ev_g["weights_decision"], [0.15, 0.20])}
            store["dnb_0.15"].append(dg[0.15] - dc[0.15])
            store["dnb_0.20"].append(dg[0.20] - dc[0.20])
        if (b + 1) % 50 == 0:
            print(f"  [bootstrap temporal] {b+1}/{B_TEMP} in {time.time()-t0:.0f}s")
    temporal["bootstrap_method"] = "joint_development_and_holdout_resampling"
    temporal["bootstrap"] = {k: quantile_ci(v) for k, v in boot_joint.items()}
    temporal["bootstrap_dev_only"] = {k: quantile_ci(v) for k, v in boot_dev_only.items()}
    temporal["development_oof"] = dev_eval
    # Curves for the figure use the original temporal fit, stored above.
    temporal["dca_curve_clinical"] = temporal.get("clinical", {}).get("dca", [])
    temporal["dca_curve_genomic"] = temporal.get("genomic", {}).get("dca", [])
    return temporal


def group_cif_table(df: pd.DataFrame, col: str, horizons=(12.0, 24.0)) -> dict:
    out = {}
    for key, sub in df.groupby(col):
        rec = {"n": int(len(sub)), "cns_events": int((sub["status"] == 1).sum()), "deaths": int((sub["status"] == 2).sum())}
        for h in horizons:
            rec[f"m{int(h)}"] = {
                "cif": aj_cif(sub["time"], sub["status"], h, cause=1),
                "cif_death": aj_cif(sub["time"], sub["status"], h, cause=2),
                "km": km_event_prob(sub["time"], sub["status"], h),
                "n_risk": n_at_risk(sub["time"], h),
            }
            cif = rec[f"m{int(h)}"]["cif"]
            km = rec[f"m{int(h)}"]["km"]
            rec[f"m{int(h)}"]["km_minus_cif"] = km - cif
            rec[f"m{int(h)}"]["km_relative_bias_pct"] = (100.0 * (km - cif) / cif) if cif and cif > 0.005 else None
        out[str(key)] = rec
    return out


def bootstrap_cif_groups(df: pd.DataFrame, masks: dict, horizons=(12.0, 24.0)) -> dict:
    rng = np.random.default_rng(SEED + 7)
    times = df["time"].to_numpy(dtype=float)
    status = df["status"].to_numpy(dtype=int)
    n = len(df)
    point = {}
    stores = {k: {h: [] for h in horizons} for k in masks}
    km_stores = {k: {h: [] for h in horizons} for k in masks}
    for k, mask in masks.items():
        m = mask.to_numpy() if hasattr(mask, "to_numpy") else np.asarray(mask)
        point[k] = {}
        for h in horizons:
            point[k][h] = {
                "cif": aj_cif(times[m], status[m], h),
                "km": km_event_prob(times[m], status[m], h),
                "n": int(m.sum()),
                "events": int((status[m] == 1).sum()),
            }
    t0 = time.time()
    for b in range(B_CIF):
        ix = rng.integers(0, n, n)
        tt, ss = times[ix], status[ix]
        for k, mask in masks.items():
            m = mask.to_numpy()[ix] if hasattr(mask, "to_numpy") else np.asarray(mask)[ix]
            if m.sum() < 25:
                continue
            for h in horizons:
                stores[k][h].append(aj_cif(tt[m], ss[m], h))
                km_stores[k][h].append(km_event_prob(tt[m], ss[m], h))
        if (b + 1) % 100 == 0:
            print(f"  [bootstrap cif] {b+1}/{B_CIF} in {time.time()-t0:.0f}s")
    out = {}
    for k in masks:
        out[k] = {"n": point[k][horizons[0]]["n"], "events": point[k][horizons[0]]["events"]}
        for h in horizons:
            ci = quantile_ci(stores[k][h])
            kmci = quantile_ci(km_stores[k][h])
            cif = point[k][h]["cif"]
            km = point[k][h]["km"]
            out[k][f"m{int(h)}"] = {
                "cif": cif, "cif_lo": ci["lo"], "cif_hi": ci["hi"],
                "km": km, "km_lo": kmci["lo"], "km_hi": kmci["hi"],
                "km_relative_bias_pct": (100.0 * (km - cif) / cif) if cif and cif > 0.005 else None,
                "n_boot": ci["n_boot"],
            }
    return out


def curve_rows(df: pd.DataFrame, group_col: str, grid) -> pd.DataFrame:
    rows = []
    for key, sub in df.groupby(group_col):
        for t in grid:
            rows.append({
                "group": key, "time": float(t),
                "cif_cns": aj_cif(sub["time"], sub["status"], t, 1),
                "cif_death": aj_cif(sub["time"], sub["status"], t, 2),
                "km_cns": km_event_prob(sub["time"], sub["status"], t),
                "n": int(len(sub)),
            })
    return pd.DataFrame(rows)


def wgd_ancestry(linked: pd.DataFrame) -> dict:
    d = linked[linked["wgd_exact"].notna() & linked["subtype"].ne("Unknown") & linked["ANCESTRY_MODEL"].notna()].copy()
    rows = {}
    for anc, sub in d.groupby("ANCESTRY_MODEL"):
        rows[str(anc)] = {
            "n": int(len(sub)),
            "wgd_n": int((sub["wgd_exact"] == 1).sum()),
            "wgd_pct": float((sub["wgd_exact"] == 1).mean() * 100.0),
        }
    pair = d[d["ANCESTRY_MODEL"].isin(["AFR", "nonASJ-EUR"])].copy()
    pair["y"] = (pair["wgd_exact"] == 1).astype(int)
    pair["afr"] = (pair["ANCESTRY_MODEL"] == "AFR").astype(int)
    pair["her2_hrpos"] = (pair["subtype"] == "HR+/HER2+").astype(int)
    pair["her2_hrneg"] = (pair["subtype"] == "HR-/HER2+").astype(int)
    pair["tnbc"] = (pair["subtype"] == "TNBC").astype(int)
    u = sm.Logit(pair["y"], sm.add_constant(pair[["afr"]])).fit(disp=False)
    a = sm.Logit(pair["y"], sm.add_constant(pair[["afr", "her2_hrpos", "her2_hrneg", "tnbc"]])).fit(disp=False)

    def pack(fit, name):
        return {
            "or": float(np.exp(fit.params[name])),
            "lo": float(np.exp(fit.conf_int().loc[name, 0])),
            "hi": float(np.exp(fit.conf_int().loc[name, 1])),
            "p": float(fit.pvalues[name]),
            "n": int(len(pair)),
            "afr_n": int(pair["afr"].sum()),
        }

    by_sub = {}
    for sub_name, sub in d.groupby("subtype"):
        by_sub[str(sub_name)] = {
            "n": int(len(sub)),
            "wgd_n": int((sub["wgd_exact"] == 1).sum()),
            "wgd_pct": float((sub["wgd_exact"] == 1).mean() * 100.0),
        }
    return {
        "n_exact_wgd": int(len(d)),
        "by_ancestry": rows,
        "by_subtype": by_sub,
        "afr_vs_nonasj_unadjusted": pack(u, "afr"),
        "afr_vs_nonasj_subtype_adjusted": pack(a, "afr"),
        "fga_scale_note": "exact index sample only; missing and non-exact calls excluded",
    }


def era_cohorts() -> pd.DataFrame:
    full = pd.read_csv(DER / "msk_chord_full_5368.csv", low_memory=False)
    full["subtype"] = [subtype_of(h, z) for h, z in zip(full["HR"], full["HER2"])]
    full["prior_cat"] = full["PRIOR_MED_TO_MSK"].map(prior_cat)
    full["age_seq"] = pd.to_numeric(full["AGE_AT_SEQ_EST"], errors="coerce")
    cns = full[full["T_CNS"].notna() & (full["T_CNS"] > 0)].copy()
    cns = cns[cns["OS_DAYS"] > cns["T_CNS"] + 0.5].copy()
    cns["time"] = (cns["OS_DAYS"] - cns["T_CNS"]) / DPM
    cns["event"] = cns["OS_EVENT"].astype(int)
    cns["age_cns"] = cns["age_seq"] + cns["T_CNS"] / 365.25
    cns["age10"] = (cns["age_cns"] - 55.0) / 10.0
    cns["prior_yes"] = (cns["prior_cat"] == "Prior").astype(int)
    cns["prior_unk"] = (cns["prior_cat"] == "Unknown").astype(int)
    cns["prior_bin_legacy"] = cns["prior_yes"]
    cns["visc"] = (cns["T_VISC"].notna() & (cns["T_VISC"] <= cns["T_CNS"])).astype(int)
    cns["visc_plus30"] = (cns["T_VISC"].notna() & (cns["T_VISC"] <= cns["T_CNS"] + 30)).astype(int)
    cns["met_sample"] = (cns["SAMPLE_TYPE"] == "Metastasis").astype(int)
    cns["agents"] = pd.to_numeric(cns["N_AGENTS_PRE_SEQ"], errors="coerce").fillna(0)
    cns["rt_peri"] = cns["RT_PERI_CNS"].astype(int)
    cns["cns_within_18m"] = cns["T_CNS"] <= 18 * DPM
    m1 = full[full["T_M1"].notna() & (full["T_M1"] > 0)].copy()
    m1 = m1[m1["OS_DAYS"] > m1["T_M1"] + 0.5].copy()
    m1["time"] = (m1["OS_DAYS"] - m1["T_M1"]) / DPM
    m1["event"] = m1["OS_EVENT"].astype(int)
    m1["age_m1"] = m1["age_seq"] + m1["T_M1"] / 365.25
    m1["age10"] = (m1["age_m1"] - 55.0) / 10.0
    m1["prior_yes"] = (m1["prior_cat"] == "Prior").astype(int)
    m1["prior_unk"] = (m1["prior_cat"] == "Unknown").astype(int)
    m1["visc"] = (m1["T_VISC"].notna() & (m1["T_VISC"] <= m1["T_M1"])).astype(int)
    m1["met_sample"] = (m1["SAMPLE_TYPE"] == "Metastasis").astype(int)
    m1["agents"] = pd.to_numeric(m1["N_AGENTS_PRE_SEQ"], errors="coerce").fillna(0)
    m1["subtype"] = [subtype_of(h, z) for h, z in zip(m1["HR"], m1["HER2"])]
    return cns, m1


def reverse_km_median(time, event) -> float:
    km = KaplanMeierFitter()
    km.fit(time, event_observed=(np.asarray(event) == 0).astype(int))
    med = float(km.median_survival_time_)
    return med if np.isfinite(med) else None


def km_summary(time, event) -> dict:
    km = KaplanMeierFitter()
    km.fit(time, event_observed=event)
    med = float(km.median_survival_time_)
    rec = {"n": int(len(time)), "deaths": int(np.sum(event)), "median": med if np.isfinite(med) else None}
    ci = km.confidence_interval_survival_function_
    for h in (12, 24):
        rec[f"os{h}"] = float(km.predict(h))
        # confidence interval column names vary
        try:
            rec[f"os{h}_lo"] = float(km.predict(h) and ci.iloc[:, 0].reindex([h], method=None).values[0] if False else np.nan)
        except Exception:
            pass
        s = km.confidence_interval_survival_function_
        # interpolate
        idx = s.index.to_numpy(dtype=float)
        if idx.size:
            j = np.searchsorted(idx, h, side="right") - 1
            j = int(np.clip(j, 0, len(idx) - 1))
            rec[f"os{h}_lo"] = float(s.iloc[j, 0])
            rec[f"os{h}_hi"] = float(s.iloc[j, 1])
    rec["median_fu_reverse_km"] = reverse_km_median(time, event)
    rec["max_time"] = float(np.max(time))
    return rec


COV_CORRECT = ["age10", "prior_yes", "prior_unk", "agents", "visc", "met_sample"]
COV_LEGACY = ["age10", "prior_bin_legacy", "agents", "visc_plus30", "met_sample", "rt_peri"]


def ow_contrast(df: pd.DataFrame, covs: list[str], tau: float) -> dict:
    d = df[df["ERA"].isin(["Early_2014_2017", "Modern_2021_2023"])].copy()
    d = d[d["age10"].notna() & np.isfinite(d["age10"]) & d["age_cns"].between(18, 100)].copy() if "age_cns" in d.columns else d[d["age10"].notna()].copy()
    d["tr"] = (d["ERA"] == "Modern_2021_2023").astype(int)
    if d["tr"].nunique() < 2 or d["tr"].sum() < 15 or (d["tr"] == 0).sum() < 15:
        return {"error": "sparse era contrast", "n": int(len(d))}
    use_covs = [c for c in covs if c in d.columns and d[c].nunique(dropna=True) > 1]
    d = d.dropna(subset=use_covs + ["time", "event", "tr"])
    ps = fit_ps(d["tr"].to_numpy(), d[use_covs])
    w = np.where(d["tr"].to_numpy() == 1, 1.0 - ps, ps)
    d = d.assign(ps=ps, ow=w)
    smd_pre = {c: weighted_smd(d[c], d["tr"], np.ones(len(d))) for c in use_covs}
    smd_post = {c: weighted_smd(d[c], d["tr"], d["ow"]) for c in use_covs}
    early = d[d["tr"] == 0]
    modern = d[d["tr"] == 1]
    rmst_e = rmst_km(early["time"], early["event"], tau)
    rmst_m = rmst_km(modern["time"], modern["event"], tau)
    rmst_e_w = rmst_km(early["time"], early["event"], tau, weights=early["ow"])
    rmst_m_w = rmst_km(modern["time"], modern["event"], tau, weights=modern["ow"])
    fit = None
    try:
        cph = CoxPHFitter()
        cph.fit(d.assign(ow=d["ow"])[["time", "event", "tr", "ow"]], "time", "event", weights_col="ow", robust=True, show_progress=False)
        fit = tidy_fit(cph, d, "event")
    except Exception as exc:
        fit = {"error": str(exc)}
    # Unweighted multivariable Cox on the same two eras.
    mv, used, _ = fit_cox(d, use_covs + ["tr"], "event")
    return {
        "n_early": int((d["tr"] == 0).sum()),
        "n_modern": int((d["tr"] == 1).sum()),
        "deaths_early": int(early["event"].sum()),
        "deaths_modern": int(modern["event"].sum()),
        "ess_early": ess(early["ow"]),
        "ess_modern": ess(modern["ow"]),
        "max_smd_pre": float(max(smd_pre.values()) if smd_pre else np.nan),
        "max_smd_post": float(max(smd_post.values()) if smd_post else np.nan),
        "smd_pre": smd_pre,
        "smd_post": smd_post,
        "tau": tau,
        "rmst_early": rmst_e,
        "rmst_modern": rmst_m,
        "rmst_diff_unweighted": rmst_m - rmst_e,
        "rmst_early_weighted": rmst_e_w,
        "rmst_modern_weighted": rmst_m_w,
        "rmst_diff_weighted": rmst_m_w - rmst_e_w,
        "ow_cox": fit,
        "mv_cox": tidy_fit(mv, used, "event") if mv is not None else None,
        "km_early": km_summary(early["time"], early["event"]),
        "km_modern": km_summary(modern["time"], modern["event"]),
    }


def bootstrap_rmst(df: pd.DataFrame, covs: list[str], tau: float) -> dict:
    d0 = df[df["ERA"].isin(["Early_2014_2017", "Modern_2021_2023"])].copy()
    if "age_cns" in d0.columns:
        d0 = d0[d0["age_cns"].between(18, 100)]
    d0 = d0[np.isfinite(d0["age10"])].copy().reset_index(drop=True)
    rng = np.random.default_rng(SEED + 11)
    diffs_w, diffs_u, hrs = [], [], []
    for _ in range(B_ERA):
        ix = rng.integers(0, len(d0), len(d0))
        sample = d0.iloc[ix]
        try:
            rec = ow_contrast(sample, covs, tau)
        except Exception:
            continue
        if rec.get("rmst_diff_weighted") is None or rec.get("error"):
            continue
        diffs_w.append(rec["rmst_diff_weighted"])
        diffs_u.append(rec["rmst_diff_unweighted"])
        hr = term(rec.get("ow_cox"), "tr")
        if hr:
            hrs.append(hr["hr"])
    return {
        "rmst_diff_weighted": quantile_ci(diffs_w),
        "rmst_diff_unweighted": quantile_ci(diffs_u),
        "ow_hr": quantile_ci(hrs),
    }


def choose_tau(df: pd.DataFrame) -> float:
    sub = df[df["ERA"].isin(["Early_2014_2017", "Modern_2021_2023"])]
    mins = []
    for era, g in sub.groupby("ERA"):
        mins.append(float(g["time"].max()))
    cap = min(mins) if mins else 24.0
    return float(min(24.0, math.floor(cap)))


def counting_drug(df: pd.DataFrame, drug_col: str) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        start_day = getattr(r, drug_col)
        ent, ex, ev = 0.0, float(r.time), int(r.event)
        if ex <= ent:
            continue
        if pd.isna(start_day):
            switch = math.inf
        else:
            switch = (float(start_day) - float(r.T_CNS)) / DPM
        base = {
            "PATIENT_ID": r.PATIENT_ID,
            "age10": r.age10,
            "prior_yes": r.prior_yes,
            "prior_unk": r.prior_unk,
            "visc": r.visc,
        }
        if switch <= ent:
            rows.append({**base, "start": ent, "stop": ex, "event": ev, "tx": 1})
        elif switch >= ex:
            rows.append({**base, "start": ent, "stop": ex, "event": ev, "tx": 0})
        else:
            rows.append({**base, "start": ent, "stop": switch, "event": 0, "tx": 0})
            rows.append({**base, "start": switch, "stop": ex, "event": ev, "tx": 1})
    return pd.DataFrame(rows)


def drug_associations(cns: pd.DataFrame) -> dict:
    specs = {
        "her2_tucatinib_or_tdxd": ("HER2+", "T_HER2_CNSPEN"),
        "her2_tucatinib": ("HER2+", "T_TUCATINIB"),
        "her2_tdxd": ("HER2+", "T_TDXD"),
        "tnbc_sacituzumab": ("TNBC", "T_SACITUZUMAB"),
    }
    # HER2+ is SUBTYPE_3, which is HER2 == Yes. Map from subtype.
    out = {}
    her2_mask = cns["subtype"].isin(["HR+/HER2+", "HR-/HER2+"])
    tnbc_mask = cns["subtype"] == "TNBC"
    for name, (family, col) in specs.items():
        sub = cns[her2_mask].copy() if family == "HER2+" else cns[tnbc_mask].copy()
        sub = sub[sub["age_cns"].between(18, 100)]
        exposed = int(sub[col].notna().sum()) if col in sub.columns else 0
        cp = counting_drug(sub, col)
        if cp.empty or cp["tx"].sum() == 0:
            out[name] = {"n": int(len(sub)), "exposed": exposed, "error": "no exposure"}
            continue
        fit, used, _ = fit_cox(cp, ["tx", "age10", "prior_yes", "prior_unk", "visc"], "event", duration="stop", entry="start", cluster="PATIENT_ID")
        out[name] = {
            "n": int(len(sub)),
            "exposed": exposed,
            "cox": tidy_fit(fit, used, "event") if fit is not None else None,
        }
        print(f"  [drug {name}] n={len(sub)} exposed={exposed}")
    return out


def imaging_audit() -> dict:
    full = pd.read_csv(DER / "msk_chord_full_5368.csv", usecols=["PATIENT_ID", "ERA", "GENE_PANEL"], low_memory=False)
    tpg = pd.read_csv(RAW / "supplemental/msk_chord_2024_breast_timeline_progression.tsv.gz", sep="\t", usecols=["PATIENT_ID", "PROCEDURE_TYPE"], low_memory=False)
    any_mr = tpg.groupby("PATIENT_ID")["PROCEDURE_TYPE"].apply(lambda s: bool((s == "MR").any()))
    n_mr = tpg.groupby("PATIENT_ID")["PROCEDURE_TYPE"].apply(lambda s: int((s == "MR").sum()))
    n_all = tpg.groupby("PATIENT_ID").size()
    pat = full.merge(any_mr.rename("any_mr"), on="PATIENT_ID", how="inner")
    pat = pat.merge(n_mr.rename("n_mr"), on="PATIENT_ID", how="left").merge(n_all.rename("n_scans"), on="PATIENT_ID", how="left")
    pat["any_mr"] = pat["any_mr"].fillna(False).astype(int)
    rows = {}
    for era, g in pat.groupby("ERA"):
        rows[str(era)] = {
            "n_patients_with_a_progression_study": int(len(g)),
            "n_any_mr": int(g["any_mr"].sum()),
            "pct_any_mr": float(g["any_mr"].mean() * 100.0),
            "mr_studies": int(g["n_mr"].sum()),
            "progression_studies": int(g["n_scans"].sum()),
        }
    early = pat[pat["ERA"] == "Early_2014_2017"]
    modern = pat[pat["ERA"] == "Modern_2021_2023"]
    both = pd.concat([early, modern], ignore_index=True)
    both["modern"] = (both["ERA"] == "Modern_2021_2023").astype(int)
    logit = sm.Logit(both["any_mr"], sm.add_constant(both[["modern"]])).fit(disp=False)
    # Patient-level MR share is not brain-specific.
    return {
        "by_era": rows,
        "patient_level_modern_vs_early_or": {
            "or": float(np.exp(logit.params["modern"])),
            "lo": float(np.exp(logit.conf_int().loc["modern", 0])),
            "hi": float(np.exp(logit.conf_int().loc["modern", 1])),
            "p": float(logit.pvalues["modern"]),
            "n": int(len(both)),
        },
        "note": "PROCEDURE_TYPE MR is any magnetic resonance study, not a brain MRI indicator. Inference is at the patient level.",
    }


def run_r(model_df: pd.DataFrame, landmark: pd.DataFrame) -> dict:
    cols = MODEL_COLS["m3"]
    mm = model_df[["PATIENT_ID", "time", "status"] + cols].dropna().copy()
    mm_path = DER / "upgrade_model_matrix.csv"
    oc_path = DER / "upgrade_landmark_outcomes.csv"
    out_path = DER / "upgrade_r_extra.json"
    mm.to_csv(mm_path, index=False)
    landmark[["PATIENT_ID", "time", "status", "subtype"]].to_csv(oc_path, index=False)
    proc = subprocess.run(["Rscript", str(RSCRIPT), str(mm_path), str(oc_path), str(out_path)], capture_output=True, text=True)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)
        raise SystemExit(f"R secondary estimators failed with code {proc.returncode}")
    return json.loads(out_path.read_text())


def cross_check_r(py_fit: dict, r_fit: dict) -> dict:
    checks = {}
    ok = True
    for name in ["wgd", "tp53", "gata3", "anc_afr"]:
        a = term(py_fit, name)
        b = r_fit["terms"].get(name) if r_fit else None
        if not a or not b:
            checks[name] = None
            continue
        gap = abs(math.log(a["hr"]) - math.log(b["hr"]))
        checks[name] = {"python_hr": a["hr"], "r_hr": b["hr"], "abs_log_gap": gap}
        if gap > 0.05:
            ok = False
    all_gaps = {}
    if py_fit and r_fit:
        for name, a in py_fit.get("terms", {}).items():
            b = r_fit.get("terms", {}).get(name)
            if a and b:
                all_gaps[name] = abs(float(a["coef"]) - float(b["coef"]))
    max_term = max(all_gaps, key=all_gaps.get) if all_gaps else None
    checks["all_covariates_max_term"] = max_term
    checks["all_covariates_max_abs_log_gap"] = all_gaps[max_term] if max_term else None
    checks["key4_max_abs_log_gap"] = max(
        checks[k]["abs_log_gap"] for k in ["wgd", "tp53", "gata3", "anc_afr"] if checks.get(k)
    )
    if not ok or (max_term and all_gaps[max_term] > 0.05):
        raise SystemExit(f"Python and R cause-specific hazards diverged: {checks}")
    print("[CROSS-CHECK] Python vs R cause-specific HRs", checks)
    return checks


def external_with_new_weights(model_df: pd.DataFrame) -> dict:
    cols = ["MUT_TP53", "MUT_GATA3", "MUT_PIK3CA", "MUT_CDH1", "MUT_PTEN", "AMP_MYC", "AMP_ERBB2", "AMP_CCND1"]
    d = model_df.copy()
    d["cns"] = (d["status"] == 1).astype(int)
    fit, used, used_cols = fit_cox(d, cols, "cns")
    weights = {name: tidy_fit(fit, used, "cns")["terms"][name]["coef"] for name in used_cols}
    r_res = {"external_transport_genomic_weights": {"terms": {k: {"coef": v} for k, v in weights.items()}}}
    spec = importlib.util.spec_from_file_location("dca_ext", BASE / "_WORK/02_code/03_dca_era_and_external_validation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ext = mod.compute_external_validations(r_res)
    e1 = ext["E1_MBCProject"]
    e1["discarded_same_sample_refit"] = {
        "reason": "A logistic model fit and evaluated in the same MBCProject sample is not external validation.",
        "auc_clinical_refit": e1.pop("auc_clinical"),
        "auc_clinical_plus_genomic_refit": e1.pop("auc_clinical_plus_genomic"),
    }
    ext["frozen_score_source"] = "cause-specific Cox fit on the day-30 landmark cohort"
    ext["frozen_score_coefficients"] = weights
    return ext


def sensitivity_specs(landmark: pd.DataFrame, linked: pd.DataFrame) -> dict:
    """Cause-specific HRs for WGD, TP53, GATA3, and AFR under alternate cohorts."""
    def one(df, label):
        d = df[df["genomic_ok"] & df["subtype"].ne("Unknown") & df["ANCESTRY_MODEL"].notna()].copy()
        if "lung" not in d.columns:
            return {"label": label, "error": "no design"}
        X = design_frame(d)
        X["time"] = d["time"].to_numpy()
        X["status"] = d["status"].to_numpy()
        X["cns"] = (X["status"] == 1).astype(int)
        fit, used, _ = fit_cox(X, MODEL_COLS["m2"], "cns")
        packed = tidy_fit(fit, used, "cns") if fit is not None else None
        keys = ["anc_afr", "wgd", "tp53", "gata3", "lung"]
        return {
            "label": label,
            "n": None if packed is None else packed["n"],
            "events": None if packed is None else packed["events"],
            "terms": None if packed is None else {k: packed["terms"].get(k) for k in keys},
        }

    # Restored incident-M1 clock, pre-M1 covariates, exact WGD.
    inc = linked[(linked["T_M1"] > 0) & linked["T_M1"].notna()].copy()
    origin = inc["T_M1"]
    prevalent = inc["T_CNS"].notna() & (inc["T_CNS"] <= origin)
    inc = inc.loc[~prevalent & (inc["OS_DAYS"] > origin + 0.5)].copy()
    inc = outcome_from_landmark(inc.assign(T_LAND=inc["T_M1"], T_CNS_ADJ=inc["T_CNS"]))
    for src, dest in [("T_BONE", "bone"), ("T_LIVER", "liver"), ("T_LUNG", "lung"), ("T_PLEURA", "pleura")]:
        inc[dest] = (inc[src].notna() & (inc[src] <= inc["T_M1"])).astype(int)
    inc["age_seq"] = inc["age_seq"] + inc["T_M1"] / 365.25
    inc["genomic_ok"] = inc["wgd_exact"].notna() & inc["FGA"].notna() & inc["age_seq"].between(18, 100)
    qc = landmark[landmark["FACETS_QC"] == "Pass"]
    no_prior = landmark[landmark["prior_cat"] == "None"]
    drop_unknown_flag = landmark[landmark["CNS_BRAIN"] != "Unknown"]
    within = landmark  # placeholder replaced below
    return {
        "landmark_primary": one(landmark, "Day-30 landmark"),
        "incident_m1_restored": one(inc, "Incident M1, day-1-to-30 CNS restored"),
        "facets_qc_pass": one(qc, "FACETS QC pass"),
        "no_prior_medication": one(no_prior, "No prior medication at MSK"),
        "cns_flag_known": one(drop_unknown_flag, "CNS flag not unknown"),
    }


def td_radiation_era_sensitivity(cns: pd.DataFrame) -> dict:
    """Overlap-weighted post-CNS era contrast adjusted for time-dependent post-CNS radiation."""
    rt = pd.read_csv(RAW / "primary/msk_chord_2024_breast_timeline_radiation.tsv.gz", sep="\t", usecols=["PATIENT_ID", "START_DATE"], low_memory=False)
    d = cns[cns["ERA"].isin(["Early_2014_2017", "Modern_2021_2023"]) & cns["age_cns"].between(18, 100)].copy()
    d["tr"] = (d["ERA"] == "Modern_2021_2023").astype(int)
    use_covs = [c for c in COV_CORRECT if c in d.columns and d[c].nunique(dropna=True) > 1]
    d = d.dropna(subset=use_covs + ["time", "event", "tr"]).copy()
    ps = fit_ps(d["tr"].to_numpy(), d[use_covs])
    d["ow"] = np.where(d["tr"].to_numpy() == 1, 1.0 - ps, ps)
    # First radiation date >= T_CNS - 14 days (site-agnostic in MSK-CHORD)
    rt_m = rt.merge(d[["PATIENT_ID", "T_CNS"]], on="PATIENT_ID", how="inner")
    rt_post = rt_m[rt_m["START_DATE"] >= rt_m["T_CNS"] - 14.0].groupby("PATIENT_ID")["START_DATE"].min()
    d["T_RT_POST"] = d["PATIENT_ID"].map(rt_post)
    rows = []
    for r in d.itertuples(index=False):
        ent, ex, ev = 0.0, float(r.time), int(r.event)
        if ex <= ent:
            continue
        if pd.isna(r.T_RT_POST):
            sw = math.inf
        else:
            sw = (float(r.T_RT_POST) - float(r.T_CNS)) / DPM
        base = {"PATIENT_ID": r.PATIENT_ID, "tr": int(r.tr), "ow": float(r.ow)}
        if sw <= ent:
            rows.append({**base, "start": ent, "stop": ex, "event": ev, "rt_td": 1})
        elif sw >= ex:
            rows.append({**base, "start": ent, "stop": ex, "event": ev, "rt_td": 0})
        else:
            rows.append({**base, "start": ent, "stop": sw, "event": 0, "rt_td": 0})
            rows.append({**base, "start": sw, "stop": ex, "event": ev, "rt_td": 1})
    cp = pd.DataFrame(rows)
    cph = CoxPHFitter()
    cph.fit(cp[["start", "stop", "event", "tr", "rt_td", "ow", "PATIENT_ID"]],
            duration_col="stop", event_col="event", entry_col="start",
            weights_col="ow", cluster_col="PATIENT_ID", robust=True, show_progress=False)
    return {
        "n_patients": int(len(d)),
        "n_post_cns_rt": int(d["T_RT_POST"].notna().sum()),
        "n_intervals": int(len(cp)),
        "cox": tidy_fit(cph, cp, "event"),
        "note": "Radiation timeline records dates without anatomic site or modality; time-dependent exposure starting at first radiation date on or after T_CNS - 14 days.",
    }


def main():
    t_start = time.time()
    self_test_cif_predictor()
    print("[1/8] Building the day-30 landmark cohort...")
    linked = prepare_base()
    landmark, flow = build_landmark(linked)
    audit_clock = incident_clock_audit(linked)
    audit_pred = legacy_predictor_audit(linked)
    print(json.dumps({"flow": flow, "clock": {k: audit_clock[k] for k in [
        "cns_in_days_1_to_30_n", "early_death_without_cns_retained_by_asymmetric_rule_n",
        "early_censor_without_cns_retained_by_asymmetric_rule_n", "cif12_absolute_difference",
    ]}}, indent=2, default=str))
    fga_note = "per_0.10_genome_fraction" if float(landmark["FGA"].median()) <= 1.5 else "per_10_percentage_points"

    print("[2/8] Cumulative incidence...")
    masks = {"overall": pd.Series(True, index=landmark.index)}
    for sub_name in ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "TNBC"]:
        masks[sub_name] = landmark["subtype"] == sub_name
    cif_boot = bootstrap_cif_groups(landmark, masks)
    by_organ = group_cif_table(landmark, "organ_state", horizons=(12.0, 24.0, 60.0))
    by_tier = group_cif_table(landmark[landmark["tier"] != "WGD_unknown"], "tier")
    by_subtype_tier = {}
    for (sub_name, tier), sub in landmark[landmark["tier"] != "WGD_unknown"].groupby(["subtype", "tier"]):
        rec = group_cif_table(sub.assign(g="x"), "g")["x"]
        by_subtype_tier[f"{sub_name}__{tier}"] = rec
    # Bootstrap 95% CIs for HR+/HER2- genomic tiers using an independent RNG stream
    hr_known = landmark[(landmark["subtype"] == "HR+/HER2-") & (landmark["tier"] != "WGD_unknown")].copy()
    rng_tier = np.random.default_rng(SEED + 19)
    hr_tier_boot = {}
    for tk in ["Double_negative", "Single_hit", "WGD_and_TP53"]:
        sub = hr_known[hr_known["tier"] == tk]
        tt = sub["time"].to_numpy(dtype=float)
        ss = sub["status"].to_numpy(dtype=int)
        n_t = len(tt)
        b12, b24 = [], []
        for _ in range(B_CIF):
            ix = rng_tier.integers(0, n_t, n_t)
            b12.append(aj_cif(tt[ix], ss[ix], 12.0, 1))
            b24.append(aj_cif(tt[ix], ss[ix], 24.0, 1))
        ci12, ci24 = quantile_ci(b12), quantile_ci(b24)
        hr_tier_boot[tk] = {
            "n": int(n_t),
            "cns_events": int((ss == 1).sum()),
            "m12": {"cif": aj_cif(tt, ss, 12.0, 1), "cif_lo": ci12["lo"], "cif_hi": ci12["hi"]},
            "m24": {"cif": aj_cif(tt, ss, 24.0, 1), "cif_lo": ci24["lo"], "cif_hi": ci24["hi"]},
        }
    at_risk_times = [0, 12, 24, 36, 48, 60]
    by_subtype_at_risk = {}
    by_subtype_60m = {}
    for sub_name in ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "TNBC"]:
        sub = landmark[landmark["subtype"] == sub_name]
        by_subtype_at_risk[sub_name] = {str(t): n_at_risk(sub["time"], float(t)) for t in at_risk_times}
        by_subtype_60m[sub_name] = {
            "cif_cns": aj_cif(sub["time"], sub["status"], 60.0, 1),
            "cif_death": aj_cif(sub["time"], sub["status"], 60.0, 2),
            "km_cns": km_event_prob(sub["time"], sub["status"], 60.0),
        }
    grid = np.round(np.arange(0, 60.01, 0.5), 2)
    curves = curve_rows(landmark[landmark["subtype"] != "Unknown"], "subtype", grid)
    curves.to_csv(DER / "upgrade_cif_subtype.csv", index=False)
    # Overall curve
    overall_rows = []
    for t in grid:
        overall_rows.append({
            "time": float(t),
            "cif_cns": aj_cif(landmark["time"], landmark["status"], t, 1),
            "cif_death": aj_cif(landmark["time"], landmark["status"], t, 2),
            "km_cns": km_event_prob(landmark["time"], landmark["status"], t),
        })
    pd.DataFrame(overall_rows).to_csv(DER / "upgrade_cif_overall.csv", index=False)

    print("[3/8] Nested cause-specific models...")
    model_src = landmark[landmark["genomic_ok"] & landmark["ANCESTRY_MODEL"].notna() & landmark["subtype"].ne("Unknown")].copy()
    X = design_frame(model_src)
    model_df = X.copy()
    model_df["time"] = model_src["time"].to_numpy()
    model_df["status"] = model_src["status"].to_numpy()
    model_df["ERA"] = model_src["ERA"].to_numpy()
    model_df["subtype"] = model_src["subtype"].to_numpy()
    model_df["PATIENT_ID"] = model_src["PATIENT_ID"].to_numpy()
    for col in ["MUT_TP53", "MUT_GATA3", "MUT_PIK3CA", "MUT_CDH1", "MUT_PTEN", "AMP_MYC", "AMP_ERBB2", "AMP_CCND1"]:
        model_df[col] = model_src[col].to_numpy()
    nested = nested_models(model_df)
    frame = nested.pop("_frame")

    print("[4/8] Temporal validation and bootstrap...")
    prediction = prediction_block(model_df)

    print("[5/8] Ancestry, WGD, and specification checks...")
    ancestry = wgd_ancestry(linked)
    ancestry["fga_unit_in_cns_models"] = fga_note
    specs = sensitivity_specs(landmark, linked)

    print("[6/8] Era, restricted mean, drugs, imaging...")
    cns, m1 = era_cohorts()
    tau = choose_tau(cns)
    print(f"  [era] post-sequencing CNS n={len(cns)}; RMST tau={tau}")
    era = {"tau_months": tau, "post_seq_cns_n": int(len(cns)), "post_seq_cns_deaths": int(cns["event"].sum())}
    era["followup_by_era"] = {}
    era["by_subtype"] = {}
    groups = {
        "ALL": cns,
        "HER2_positive": cns[cns["subtype"].isin(["HR+/HER2+", "HR-/HER2+"])],
        "HR_positive_HER2_negative": cns[cns["subtype"] == "HR+/HER2-"],
        "TNBC": cns[cns["subtype"] == "TNBC"],
    }
    for name, g in groups.items():
        block = {"n": int(len(g)), "by_era_km": {}}
        for era_name, eg in g.groupby("ERA"):
            block["by_era_km"][str(era_name)] = km_summary(eg["time"], eg["event"])
            block["by_era_km"][str(era_name)]["median_months_seq_to_cns"] = float((eg["T_CNS"] / DPM).median())
        block["ow_corrected"] = ow_contrast(g, COV_CORRECT, tau)
        block["ow_legacy_covariates"] = ow_contrast(g, COV_LEGACY, tau)
        if name in ["ALL", "HER2_positive", "TNBC", "HR_positive_HER2_negative"]:
            print(f"  [era bootstrap] {name}")
            block["ow_corrected_bootstrap"] = bootstrap_rmst(g, COV_CORRECT, tau)
        g18 = g[g["cns_within_18m"]]
        block["ow_cns_within_18_months"] = ow_contrast(g18, COV_CORRECT, min(tau, choose_tau(g18) if len(g18) else tau))
        era["by_subtype"][name] = block
    # Lead-time immune OS from incident M1.
    era["os_from_incident_m1"] = {}
    tau_m1 = choose_tau(m1)
    for name, mask in {
        "ALL": pd.Series(True, index=m1.index),
        "HER2_positive": m1["subtype"].isin(["HR+/HER2+", "HR-/HER2+"]),
        "HR_positive_HER2_negative": m1["subtype"] == "HR+/HER2-",
        "TNBC": m1["subtype"] == "TNBC",
    }.items():
        g = m1.loc[mask].copy()
        # ow_contrast expects age_cns or filters age10; add age_cns alias
        g["age_cns"] = g["age_m1"]
        era["os_from_incident_m1"][name] = {
            "n": int(len(g)),
            "tau": tau_m1,
            "ow": ow_contrast(g, COV_CORRECT, tau_m1),
        }
    era["drugs"] = drug_associations(cns)
    era["td_radiation_sensitivity"] = td_radiation_era_sensitivity(cns)
    imaging = imaging_audit()

    # KM curves for figure
    km_rows = []
    tgrid = np.arange(0, 37, 1)
    for family, g0 in [("post_cns", cns), ("from_m1", m1.assign(subtype=m1["subtype"]))]:
        g0 = g0.copy()
        g0["family_sub"] = np.where(g0["subtype"].isin(["HR+/HER2+", "HR-/HER2+"]), "HER2+",
                                    np.where(g0["subtype"] == "TNBC", "TNBC",
                                             np.where(g0["subtype"] == "HR+/HER2-", "HR+/HER2-", "Other")))
        for (sub_name, era_name), g in g0.groupby(["family_sub", "ERA"]):
            if sub_name == "Other" or len(g) < 8:
                continue
            km = KaplanMeierFitter().fit(g["time"], g["event"])
            for t in tgrid:
                km_rows.append({
                    "clock": family, "subtype": sub_name, "era": era_name, "time": int(t),
                    "surv": float(km.predict(t)), "n": int(len(g)),
                })
    pd.DataFrame(km_rows).to_csv(DER / "upgrade_km_era.csv", index=False)

    print("[7/8] Fine-Gray, ridge, Schoenfeld, external cohorts...")
    r_extra = run_r(model_df, landmark)
    cross = cross_check_r(nested["cause_specific"]["m3"], r_extra["cause_specific_r"])
    external = external_with_new_weights(model_df)

    # Characteristics for Table 1
    def dist(series):
        vc = series.value_counts(dropna=False)
        return {str(k): {"n": int(v), "pct": float(v / len(series) * 100.0)} for k, v in vc.items()}

    table1 = {
        "n": int(len(landmark)),
        "age_seq_median": float(landmark.loc[landmark["age_ok"], "age_seq"].median()),
        "age_seq_iqr": [float(landmark.loc[landmark["age_ok"], "age_seq"].quantile(0.25)),
                        float(landmark.loc[landmark["age_ok"], "age_seq"].quantile(0.75))],
        "female_n": int((landmark["GENDER"] == "Female").sum()) if "GENDER" in landmark.columns else None,
        "female_pct": float((landmark["GENDER"] == "Female").mean() * 100.0) if "GENDER" in landmark.columns else None,
        "metastatic_sample_n": int((landmark["SAMPLE_TYPE"] == "Metastasis").sum()) if "SAMPLE_TYPE" in landmark.columns else None,
        "metastatic_sample_pct": float((landmark["SAMPLE_TYPE"] == "Metastasis").mean() * 100.0) if "SAMPLE_TYPE" in landmark.columns else None,
        "subtype": dist(landmark["subtype"]),
        "ancestry": dist(landmark["ANCESTRY_MODEL"].fillna("Missing")),
        "prior_medication": dist(landmark["prior_cat"]),
        "era": dist(landmark["ERA"]),
        "organ_state": dist(landmark["organ_state"]),
        "wgd_exact_known_n": int(landmark["wgd_exact"].notna().sum()),
        "wgd_exact_missing_n": int(landmark["wgd_exact"].isna().sum()),
        "wgd_exact_positive_n": int((landmark["wgd_exact"] == 1).sum()),
        "fga_known_n": int(landmark["FGA"].notna().sum()),
        "fga_median": float(landmark["FGA"].median()),
        "fga_iqr": [float(landmark["FGA"].quantile(0.25)), float(landmark["FGA"].quantile(0.75))],
        "tp53_n": int(landmark["MUT_TP53"].sum()),
        "gata3_n": int(landmark["MUT_GATA3"].sum()),
        "pik3ca_n": int(landmark["MUT_PIK3CA"].sum()),
        "median_followup_months_reverse_km": reverse_km_median(landmark["time"], (landmark["status"] > 0).astype(int)),
    }

    payload = {
        "analysis": "day30_landmark_primary",
        "days_per_month": DPM,
        "landmark_days": LANDMARK_DAYS,
        "fga_unit": fga_note,
        "flow": flow,
        "audit": {"incident_m1_clock": audit_clock, "legacy_predictors": audit_pred},
        "cif": {
            "bootstrap": cif_boot,
            "by_organ": by_organ,
            "by_genomic_tier": by_tier,
            "by_subtype_tier": by_subtype_tier,
            "hr_tier_bootstrap": hr_tier_boot,
            "by_subtype_at_risk": by_subtype_at_risk,
            "by_subtype_60m": by_subtype_60m,
        },
        "models": {k: v for k, v in nested.items()},
        "prediction": prediction,
        "ancestry_wgd": ancestry,
        "specifications": specs,
        "era": era,
        "imaging": imaging,
        "r_secondary": r_extra,
        "python_r_crosscheck": cross,
        "external": external,
        "table1": table1,
        "software": {"python": sys.version.split()[0], "seed": SEED, "bootstrap_cif": B_CIF, "bootstrap_temporal": B_TEMP, "bootstrap_era": B_ERA},
    }
    # prediction contains large lists already trimmed. Drop nothing else huge.
    out_path = RES / "upgrade_primary.json"
    dump_json(out_path, payload)
    master_path = RES / "master_results.json"
    master = json.loads(master_path.read_text(encoding="utf-8"))
    master["upgrade_primary"] = json.loads(out_path.read_text(encoding="utf-8"))
    master["target_journal_primary"] = "Neuro-Oncology"
    dump_json(master_path, master)
    landmark_out_cols = [
        "PATIENT_ID", "time", "status", "subtype", "ERA", "ANCESTRY_MODEL", "prior_cat",
        "organ_state", "tier", "wgd_exact", "age_seq", "T_LAND", "genomic_ok",
    ]
    landmark[landmark_out_cols].to_csv(DER / "msk_landmark30.csv", index=False)
    elapsed = time.time() - t_start
    print(f"[DONE] upgrade_primary.json in {elapsed/60:.1f} min; landmark n={flow['landmark_n']}")
    # Short human summary
    b24 = cif_boot["overall"]["m24"]
    print(f"  24-month CIF {100*b24['cif']:.2f}% ({100*b24['cif_lo']:.2f}-{100*b24['cif_hi']:.2f}); KM bias {b24['km_relative_bias_pct']:.1f}%")
    print(f"  Asymmetric vs restored 12-month incident CIF {100*audit_clock['asymmetric_excluding_day_1_to_30_cns']['cif12']:.2f}% vs {100*audit_clock['restored_including_day_1_to_30_cns']['cif12']:.2f}%")


if __name__ == "__main__":
    main()
