#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(survival)
  library(cmprsk)
  library(jsonlite)
})

base <- "."
upg <- file.path(base, "results")
der <- file.path(base, "_WORK/03_results/derived")

out <- list(r_version = unbox(R.version.string))

# 1. Aalen-Johansen CIF & naive 1-KM on full landmark cohort (n=2,436)
lm_df <- read.csv(file.path(der, "msk_landmark30.csv"), stringsAsFactors = FALSE)
stopifnot(nrow(lm_df) == 2436)

eval_cif_km <- function(d, horizons = c(12, 24, 60)) {
  ci <- cuminc(d$time, d$status, cencode = 0)
  tp <- timepoints(ci, horizons)$est
  km <- survfit(Surv(time, as.integer(status == 1)) ~ 1, data = d)
  skm <- summary(km, times = horizons, extend = TRUE)
  res <- list(n = unbox(nrow(d)), cns = unbox(sum(d$status == 1)), death = unbox(sum(d$status == 2)))
  for (i in seq_along(horizons)) {
    h <- horizons[i]
    c1 <- if ("1 1" %in% rownames(tp)) as.numeric(tp["1 1", i]) else NA_real_
    c2 <- if ("1 2" %in% rownames(tp)) as.numeric(tp["1 2", i]) else NA_real_
    k1 <- 1 - as.numeric(skm$surv[i])
    res[[paste0("m", h)]] <- list(
      cif_cns_pct = unbox(c1 * 100),
      cif_death_pct = unbox(c2 * 100),
      km_cns_pct = unbox(k1 * 100),
      km_rel_bias_pct = unbox(if (!is.na(c1) && c1 > 0) 100 * (k1 - c1) / c1 else NA_real_),
      n_risk = unbox(sum(d$time >= h - 1e-9))
    )
  }
  res
}

cif_r <- list(overall = eval_cif_km(lm_df))
for (s in c("HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "TNBC")) {
  cif_r[[s]] <- eval_cif_km(lm_df[lm_df$subtype == s, ])
}
out$cif_by_subtype_r <- cif_r

# Gray's test
ci_sub <- cuminc(lm_df$time, lm_df$status, lm_df$subtype, cencode = 0)
out$gray_subtype_r <- list(
  cns_p = unbox(as.numeric(ci_sub$Tests[1, "pv"])),
  death_p = unbox(as.numeric(ci_sub$Tests[2, "pv"]))
)

# Organ state CIF & competing death
org_r <- list()
for (st in unique(lm_df$organ_state)) {
  org_r[[st]] <- eval_cif_km(lm_df[lm_df$organ_state == st, ])
}
out$cif_by_organ_r <- org_r

# 2. Cause-specific Cox (Models 0-3), Competing-death Cox (Models 2 & 3), Fine-Gray (Models 2 & 3)
mm <- read.csv(file.path(upg, "model_df_2398.csv"), stringsAsFactors = FALSE)
stopifnot(nrow(mm) == 2398)
anc_cols <- c("anc_afr", "anc_eas", "anc_sas", "anc_asj", "anc_adm")
clin_cols <- c("age10", "her2_hrpos", "her2_hrneg", "tnbc", "lung", "liver", "bone")
m2_cols <- c(anc_cols, clin_cols, "wgd", "tp53", "gata3", "pik3ca")
m3_cols <- c(m2_cols, "fga10")

tidy_cox <- function(fit) {
  sm <- summary(fit)
  cf <- sm$coefficients
  ci <- sm$conf.int
  terms <- list()
  for (rn in rownames(cf)) {
    pcol <- if ("Pr(>|z|)" %in% colnames(cf)) "Pr(>|z|)" else colnames(cf)[ncol(cf)]
    terms[[rn]] <- list(
      coef = unbox(as.numeric(cf[rn, "coef"])),
      hr = unbox(as.numeric(ci[rn, "exp(coef)"])),
      lo = unbox(as.numeric(ci[rn, "lower .95"])),
      hi = unbox(as.numeric(ci[rn, "upper .95"])),
      p = unbox(as.numeric(cf[rn, pcol]))
    )
  }
  list(n = unbox(fit$n), events = unbox(fit$nevent), concordance = unbox(as.numeric(sm$concordance[1])), terms = terms)
}

tidy_crr <- function(fg, cols) {
  cf <- as.numeric(fg$coef)
  se <- sqrt(diag(fg$var))
  z <- cf / se
  p_exact <- 2 * pnorm(-abs(z))
  zc <- qnorm(0.975)
  terms <- list()
  for (i in seq_along(cols)) {
    terms[[cols[i]]] <- list(
      coef = unbox(cf[i]),
      se = unbox(se[i]),
      shr = unbox(exp(cf[i])),
      lo = unbox(exp(cf[i] - zc * se[i])),
      hi = unbox(exp(cf[i] + zc * se[i])),
      p = unbox(p_exact[i])
    )
  }
  list(n = unbox(nrow(mm)), cns_events = unbox(sum(mm$status == 1)), competing_deaths = unbox(sum(mm$status == 2)), terms = terms)
}

model_list <- list(m0 = anc_cols, m1 = c(anc_cols, clin_cols), m2 = m2_cols, m3 = m3_cols)
cox_cns_r <- list()
cox_death_r <- list()
for (mn in names(model_list)) {
  cols <- model_list[[mn]]
  f_cns <- coxph(as.formula(paste("Surv(time, cns) ~", paste(cols, collapse = " + "))), data = mm, ties = "efron")
  f_dth <- coxph(as.formula(paste("Surv(time, death) ~", paste(cols, collapse = " + "))), data = mm, ties = "efron")
  cox_cns_r[[mn]] <- tidy_cox(f_cns)
  cox_death_r[[mn]] <- tidy_cox(f_dth)
}
out$cause_specific_cns_r <- cox_cns_r
out$competing_death_r <- cox_death_r

fg_m2 <- crr(ftime = mm$time, fstatus = mm$status, cov1 = as.matrix(mm[, m2_cols]), failcode = 1, cencode = 0)
fg_m3 <- crr(ftime = mm$time, fstatus = mm$status, cov1 = as.matrix(mm[, m3_cols]), failcode = 1, cencode = 0)
out$fine_gray_m2_r <- tidy_crr(fg_m2, m2_cols)
out$fine_gray_m3_r <- tidy_crr(fg_m3, m3_cols)

# 3. IMPACT505 temporal holdout (n=211) independent R IPCW AUC, calibration, DCA
ho <- read.csv(file.path(upg, "impact505_holdout_211.csv"), stringsAsFactors = FALSE)
stopifnot(nrow(ho) == 211)
tau <- 24.0
km_c <- survfit(Surv(time, as.integer(status == 0)) ~ 1, data = ho)
get_g <- function(tt) {
  ev_t <- pmax(tt - 1e-4, 0)
  sv <- vapply(ev_t, function(x) {
    idx <- which(km_c$time <= x)
    if (length(idx) == 0) 1.0 else km_c$surv[max(idx)]
  }, numeric(1))
  pmax(pmin(sv, 1.0), 0.05)
}
g_case <- get_g(pmin(ho$time, tau))
g_tau <- get_g(rep(tau, nrow(ho)))
y_cns <- as.integer(ho$status == 1 & ho$time <= tau)
case_mask <- ho$status == 1 & ho$time <= tau
ctrl_mask <- ho$time > tau
w_cd <- ifelse(case_mask, 1 / g_case, ifelse(ctrl_mask, 1 / g_tau, 0))
known <- (ho$status > 0 & ho$time <= tau) | (ho$time >= tau)
g_dec <- ifelse(ho$time >= tau, g_tau, g_case)
w_dec <- ifelse(known, 1 / g_dec, 0)

w_auc <- function(y, p, w) {
  m <- w > 0
  y <- y[m]; p <- p[m]; w <- w[m]
  pos <- which(y == 1); neg <- which(y == 0)
  num <- 0; den <- 0
  for (i in pos) {
    cmp <- as.numeric(p[i] > p[neg]) + 0.5 * as.numeric(p[i] == p[neg])
    num <- num + w[i] * sum(w[neg] * cmp)
    den <- den + w[i] * sum(w[neg])
  }
  num / den
}

eval_ho_r <- function(pred) {
  m <- w_dec > 0
  p_cl <- pmin(pmax(pred[m], 1e-4), 1 - 1e-4)
  lp <- qlogis(p_cl)
  fit_cal <- suppressWarnings(glm(y_cns[m] ~ lp, family = binomial(), weights = w_dec[m]))
  obs <- sum(w_dec[m] * y_cns[m]) / sum(w_dec[m])
  exp_p <- sum(w_dec[m] * p_cl) / sum(w_dec[m])
  nb_at <- function(pt) {
    odds <- pt / (1 - pt)
    sel <- pred[m] >= pt
    tp <- sum(w_dec[m][sel & y_cns[m] == 1]) / sum(w_dec[m])
    fp <- sum(w_dec[m][sel & y_cns[m] == 0]) / sum(w_dec[m])
    tp - fp * odds
  }
  list(
    auc_cd = unbox(w_auc(y_cns, pred, w_cd)),
    auc_dec = unbox(w_auc(y_cns, pred, w_dec)),
    obs_cif_ipcw = unbox(obs),
    exp_cif = unbox(exp_p),
    oe = unbox(obs / exp_p),
    cal_intercept = unbox(as.numeric(coef(fit_cal)[1])),
    cal_slope = unbox(as.numeric(coef(fit_cal)[2])),
    nb_15 = unbox(nb_at(0.15)),
    nb_20 = unbox(nb_at(0.20))
  )
}
out$impact505_holdout_r <- list(
  clinical = eval_ho_r(ho$pred_clinical_24m),
  genomic = eval_ho_r(ho$pred_genomic_24m)
)

# 4. Post-CNS Era Overlap Weighting in R (primary & subtype-adjusted; 12m, 18m, 24m RMST + weighted Cox)
cns <- read.csv(file.path(upg, "post_cns_905.csv"), stringsAsFactors = FALSE)
stopifnot(nrow(cns) == 905)

rmst_w_r <- function(time, event, w, tau) {
  sf <- survfit(Surv(time, event) ~ 1, weights = w)
  tt <- c(0, sf$time)
  ss <- c(1, sf$surv)
  area <- 0
  for (i in seq_along(tt)) {
    t0 <- tt[i]
    if (t0 >= tau) break
    t1 <- if (i < length(tt)) min(tt[i + 1], tau) else tau
    area <- area + ss[i] * (t1 - t0)
  }
  area
}

ow_r_run <- function(df, covs) {
  d <- df[df$ERA %in% c("Early_2014_2017", "Modern_2021_2023") & !is.na(df$age_cns) & df$age_cns >= 18 & df$age_cns <= 100, ]
  d$tr <- as.integer(d$ERA == "Modern_2021_2023")
  keep <- covs[vapply(covs, function(c) length(unique(d[[c]])) > 1, logical(1))]
  ps_fit <- glm(as.formula(paste("tr ~", paste(keep, collapse = " + "))), data = d, family = binomial())
  ps <- pmin(pmax(as.numeric(fitted(ps_fit)), 1e-4), 1 - 1e-4)
  d$ow <- ifelse(d$tr == 1, 1 - ps, ps)
  e <- d[d$tr == 0, ]; m <- d[d$tr == 1, ]
  # SMD post
  smds <- vapply(keep, function(c) {
    m1 <- weighted.mean(m[[c]], m$ow); m0 <- weighted.mean(e[[c]], e$ow)
    v1 <- sum(m$ow * (m[[c]] - m1)^2) / sum(m$ow)
    v0 <- sum(e$ow * (e[[c]] - m0)^2) / sum(e$ow)
    abs(m1 - m0) / sqrt((v1 + v0) / 2 + 1e-12)
  }, numeric(1))
  cx <- coxph(Surv(time, event) ~ tr, data = d, weights = ow, robust = TRUE)
  sm <- summary(cx)
  list(
    n_early = unbox(nrow(e)), n_modern = unbox(nrow(m)),
    ess_early = unbox((sum(e$ow)^2) / sum(e$ow^2)),
    ess_modern = unbox((sum(m$ow)^2) / sum(m$ow^2)),
    max_smd_post = unbox(max(smds)),
    rmst12_diff = unbox(rmst_w_r(m$time, m$event, m$ow, 12) - rmst_w_r(e$time, e$event, e$ow, 12)),
    rmst18_diff = unbox(rmst_w_r(m$time, m$event, m$ow, 18) - rmst_w_r(e$time, e$event, e$ow, 18)),
    rmst24_early = unbox(rmst_w_r(e$time, e$event, e$ow, 24)),
    rmst24_modern = unbox(rmst_w_r(m$time, m$event, m$ow, 24)),
    rmst24_diff = unbox(rmst_w_r(m$time, m$event, m$ow, 24) - rmst_w_r(e$time, e$event, e$ow, 24)),
    ow_hr = unbox(as.numeric(sm$conf.int[1, "exp(coef)"])),
    ow_lo = unbox(as.numeric(sm$conf.int[1, "lower .95"])),
    ow_hi = unbox(as.numeric(sm$conf.int[1, "upper .95"])),
    ow_p = unbox(as.numeric(sm$coefficients[1, "Pr(>|z|)"]))
  )
}

cov_base <- c("age10", "prior_yes", "prior_unk", "agents", "visc", "met_sample")
cov_sub <- c(cov_base, "sub_her2_hrpos", "sub_her2_hrneg", "sub_tnbc")

out$era_ow_r <- list(
  ALL = ow_r_run(cns, cov_base),
  ALL_plus_subtype = ow_r_run(cns, cov_sub),
  HER2_positive = ow_r_run(cns[cns$subtype %in% c("HR+/HER2+", "HR-/HER2+"), ], cov_base),
  HR_positive_HER2_negative = ow_r_run(cns[cns$subtype == "HR+/HER2-", ], cov_base),
  TNBC = ow_r_run(cns[cns$subtype == "TNBC", ], cov_base)
)

write_json(out, file.path(upg, "r_full_crosscheck.json"), auto_unbox = FALSE, pretty = TRUE, digits = 8, na = "null")
cat("[R] Full cross-check complete!\n")
cat("  Overall 24m CIF:", round(out$cif_by_subtype_r$overall$m24$cif_cns_pct, 2), "% | KM:", round(out$cif_by_subtype_r$overall$m24$km_cns_pct, 2), "%\n")
cat("  TNBC 24m CIF:", round(out$cif_by_subtype_r$TNBC$m24$cif_cns_pct, 2), "% | KM:", round(out$cif_by_subtype_r$TNBC$m24$km_cns_pct, 2), "% | Bias:", round(out$cif_by_subtype_r$TNBC$m24$km_rel_bias_pct, 2), "%\n")
cat("  IMPACT505 Genomic AUC:", round(out$impact505_holdout_r$genomic$auc_cd, 4), "Slope:", round(out$impact505_holdout_r$genomic$cal_slope, 4), "OE:", round(out$impact505_holdout_r$genomic$oe, 4), "\n")
cat("  Era ALL OW HR:", round(out$era_ow_r$ALL$ow_hr, 4), "dRMST24:", round(out$era_ow_r$ALL$rmst24_diff, 3), "\n")
cat("  Era ALL+Subtype OW HR:", round(out$era_ow_r$ALL_plus_subtype$ow_hr, 4), "dRMST24:", round(out$era_ow_r$ALL_plus_subtype$rmst24_diff, 3), "maxSMD:", round(out$era_ow_r$ALL_plus_subtype$max_smd_post, 6), "\n")
