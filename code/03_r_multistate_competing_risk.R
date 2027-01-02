#!/usr/bin/env Rscript
# Stage 2/3 — Primary R 4.5.3 Multi-State, Competing-Risk (Aalen-Johansen & Fine-Gray),
# Hierarchical Ridge Shrinkage (glmnet), and Dual-Clock Overlap-Weighted Therapeutic-Era Models
# for Study (B09).
suppressPackageStartupMessages({
  library(survival)
  library(cmprsk)
  library(glmnet)
  library(jsonlite)
  library(dplyr)
  library(tidyr)
})

set.seed(20261211)

base_dir <- "."
der_dir  <- file.path(base_dir, "_WORK/03_results/derived")
res_dir  <- file.path(base_dir, "_WORK/03_results")
ver_dir  <- file.path(base_dir, "_WORK/06_verification")

# Save R session info for verification gate
sink(file.path(ver_dir, "r_session_info.txt"))
cat("R Session Info — Study (B09)\n")
cat("Generated:", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"), "\n\n")
print(sessionInfo())
sink()

surv_lt <- read.csv(file.path(der_dir, "msk_m1_surveillance_lt.csv"), stringsAsFactors = FALSE)
ms_long <- read.csv(file.path(der_dir, "msk_multistate_long.csv"), stringsAsFactors = FALSE)
cns_era <- read.csv(file.path(der_dir, "msk_cns_era_cohort.csv"), stringsAsFactors = FALSE)
m1_era  <- read.csv(file.path(der_dir, "msk_m1_era_cohort.csv"), stringsAsFactors = FALSE)
linked  <- read.csv(file.path(der_dir, "msk_linked_4567.csv"), stringsAsFactors = FALSE)

# Helper: extract CIF (status==1 CNS, status==2 Non-CNS Death) & naive 1-KM at times 12, 24, 36m
calc_cif_vs_km <- function(df, times = c(12, 24, 36)) {
  if (nrow(df) < 10) return(NULL)
  f_stat <- factor(df$STATUS, levels = c(0, 1, 2), labels = c("censor", "cns", "death"))
  aj <- survfit(Surv(TIME_FROM_ENTRY_M, f_stat) ~ 1, data = df)
  km <- survfit(Surv(TIME_FROM_ENTRY_M, STATUS == 1) ~ 1, data = df)
  out <- list(
    n = nrow(df),
    cns_events = sum(df$STATUS == 1),
    comp_deaths = sum(df$STATUS == 2),
    censored = sum(df$STATUS == 0)
  )
  for (tt in times) {
    s_aj <- summary(aj, times = tt, extend = TRUE)
    s_km <- summary(km, times = tt, extend = TRUE)
    # pstate columns: 1=(s0), 2=cns, 3=death
    cif_cns <- as.numeric(s_aj$pstate[1, 2])
    se_cns  <- as.numeric(s_aj$std.err[1, 2])
    cif_dth <- as.numeric(s_aj$pstate[1, 3])
    se_dth  <- as.numeric(s_aj$std.err[1, 3])
    km_cns  <- 1.0 - as.numeric(s_km$surv[1])
    rel_bias <- ifelse(cif_cns > 1e-6, (km_cns - cif_cns) / cif_cns * 100.0, NA_real_)
    nns <- ifelse(cif_cns > 1e-6, 1.0 / cif_cns, NA_real_)
    lo_cns <- max(0, cif_cns - 1.96 * se_cns)
    hi_cns <- min(1, cif_cns + 1.96 * se_cns)
    out[[paste0("m", tt)]] <- list(
      cif_cns = cif_cns,
      cif_cns_lo = lo_cns,
      cif_cns_hi = hi_cns,
      cif_death = cif_dth,
      cif_death_lo = max(0, cif_dth - 1.96 * se_dth),
      cif_death_hi = min(1, cif_dth + 1.96 * se_dth),
      naive_km_cns = km_cns,
      km_abs_bias_pct = (km_cns - cif_cns) * 100.0,
      km_rel_bias_pct = rel_bias,
      nns = nns,
      nns_lo = ifelse(hi_cns > 1e-6, 1.0 / hi_cns, NA_real_),
      nns_hi = ifelse(lo_cns > 1e-6, 1.0 / lo_cns, NA_real_)
    )
  }
  out
}

# Helper: extract Cox HR table cleanly
tidy_cox <- function(fit) {
  sm <- summary(fit)
  cf <- sm$coefficients
  ci <- sm$conf.int
  res <- list()
  for (rn in rownames(cf)) {
    pcol <- if ("Pr(>|z|)" %in% colnames(cf)) "Pr(>|z|)" else colnames(cf)[ncol(cf)]
    res[[rn]] <- list(
      coef = as.numeric(cf[rn, "coef"]),
      hr = as.numeric(ci[rn, "exp(coef)"]),
      lo = as.numeric(ci[rn, "lower .95"]),
      hi = as.numeric(ci[rn, "upper .95"]),
      p = as.numeric(cf[rn, pcol])
    )
  }
  list(n = fit$n, nevent = fit$nevent, concordance = as.numeric(sm$concordance[1]), concordance_se = as.numeric(sm$concordance[2]), terms = res)
}

# Helper: extract cmprsk::crr Fine-Gray table cleanly
tidy_crr <- function(fit, cov_names) {
  sm <- summary(fit)
  cf <- sm$coef
  ci <- sm$conf.int
  res <- list()
  for (i in seq_along(cov_names)) {
    rn <- cov_names[i]
    res[[rn]] <- list(
      coef = as.numeric(cf[i, "coef"]),
      shr = as.numeric(ci[i, "exp(coef)"]),
      lo = as.numeric(ci[i, "2.5%"]),
      hi = as.numeric(ci[i, "97.5%"]),
      p = as.numeric(cf[i, "p-value"])
    )
  }
  list(n = fit$n, terms = res)
}

results <- list()

# ==============================================================================
# PART 1: AALEN-JOHANSEN 4-STATE ORGAN CASCADE (Bone-only -> Visceral -> CNS -> Death)
# ==============================================================================
cat("[R 1/6] Running 4-state Aalen-Johansen multi-state model...\n")
# Transition counts
trans_tbl <- ms_long %>%
  group_by(from_state, to_state) %>%
  summarise(n = n(), median_dur_m = median(tstop - tstart), .groups = "drop")

# Fit Aalen-Johansen state occupancy from Bone-only entry and from Visceral entry (prospective from surveillance entry)
fit_ms_from <- function(start_s, times = c(6, 12, 24, 36, 48, 60)) {
  sub <- ms_long %>% filter(INIT_STATE_AT_ENTRY == start_s)
  # Build survival multi-state factor (first level MUST be censor)
  sub$ev_fac <- factor(sub$to_state, levels = c("Censor", "Bone_only", "Visceral", "CNS", "Death"))
  # Use survfit(Surv(tstart_entry, tstop_entry, ev_fac) ~ 1, id=PATIENT_ID, istate=from_state)
  sub$istate <- factor(sub$from_state, levels = c("Bone_only", "Visceral", "CNS", "Death"))
  sf <- survfit(Surv(tstart_entry, tstop_entry, ev_fac) ~ 1, data = sub, id = PATIENT_ID, istate = istate)
  sm <- summary(sf, times = times, extend = TRUE)
  st_names <- sf$states
  rows <- list()
  for (i in seq_along(times)) {
    row <- list(month = times[i])
    for (j in seq_along(st_names)) {
      row[[st_names[j]]] <- as.numeric(sm$pstate[i, j])
      row[[paste0(st_names[j], "_se")]] <- as.numeric(sm$std.err[i, j])
    }
    rows[[i]] <- row
  }
  list(n_patients = length(unique(sub$PATIENT_ID)), states = st_names, trajectory = rows)
}

results$multistate <- list(
  transition_counts = trans_tbl,
  from_bone_only = fit_ms_from("Bone_only"),
  from_visceral = fit_ms_from("Visceral"),
  from_cns = fit_ms_from("CNS")
)

# Transition-specific left-truncated cause-specific Cox models on M1 clock
trans_cox <- list()
for (pair in list(c("Bone_only", "Visceral"), c("Bone_only", "CNS"), c("Visceral", "CNS"), c("Visceral", "Death"), c("CNS", "Death"))) {
  fr <- pair[1]; to <- pair[2]
  sub <- ms_long %>%
    filter(from_state == fr, !is.na(WGD_INDEX), !is.na(AGE_PRIMARY), !is.na(FGA)) %>%
    mutate(
      ev = as.integer(to_state == to),
      age10 = (AGE_PRIMARY - 50) / 10,
      fga10 = FGA * 10,
      SUBTYPE = factor(SUBTYPE, levels = c("HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "TNBC")),
      ANCESTRY_MODEL = factor(ANCESTRY_MODEL, levels = c("nonASJ-EUR", "ASJ-EUR", "AFR", "EAS", "SAS", "ADMIX_OTHER"))
    )
  if (sum(sub$ev) >= 20) {
    fit <- coxph(Surv(tstart, tstop, ev) ~ age10 + SUBTYPE + ANCESTRY_MODEL + WGD_INDEX + MUT_TP53 + MUT_GATA3, data = sub)
    trans_cox[[paste0(fr, "_to_", to)]] <- tidy_cox(fit)
  }
}
results$multistate$transition_cox <- trans_cox

# ==============================================================================
# PART 2: COMPETING-RISK AALEN-JOHANSEN CIF vs NAIVE KM BIAS AUDIT (N = 2,572)
# ==============================================================================
cat("[R 2/6] Computing Aalen-Johansen CIF vs Naive KM bias across strata...\n")
cif_audit <- list(
  overall = calc_cif_vs_km(surv_lt),
  by_subtype = list(),
  by_organ = list(),
  by_wgd = list(),
  by_ancestry = list(),
  by_tp53 = list(),
  by_subtype_x_organ = list(),
  by_subtype_x_wgd = list()
)
for (s in c("HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "TNBC")) {
  cif_audit$by_subtype[[s]] <- calc_cif_vs_km(surv_lt %>% filter(SUBTYPE == s))
}
for (o in c("Bone_only", "Lung_visceral", "Liver_visceral", "Liver_and_Lung", "Other_visceral")) {
  cif_audit$by_organ[[o]] <- calc_cif_vs_km(surv_lt %>% filter(ORGAN_STATE_ENTRY == o))
}
for (w in c(0, 1)) {
  lbl <- ifelse(w == 1, "WGD_pos", "WGD_neg")
  cif_audit$by_wgd[[lbl]] <- calc_cif_vs_km(surv_lt %>% filter(WGD_INDEX == w))
}
for (a in c("nonASJ-EUR", "ASJ-EUR", "AFR", "EAS", "SAS", "ADMIX_OTHER")) {
  cif_audit$by_ancestry[[a]] <- calc_cif_vs_km(surv_lt %>% filter(ANCESTRY_MODEL == a))
}
for (tp in c(0, 1)) {
  lbl <- ifelse(tp == 1, "TP53_mut", "TP53_wt")
  cif_audit$by_tp53[[lbl]] <- calc_cif_vs_km(surv_lt %>% filter(MUT_TP53 == tp))
}
# Gray's test for CIF differences
gr_sub <- cuminc(surv_lt$TIME_FROM_ENTRY_M, surv_lt$STATUS, group = surv_lt$SUBTYPE)
gr_wgd <- cuminc(surv_lt$TIME_FROM_ENTRY_M[!is.na(surv_lt$WGD_INDEX)], surv_lt$STATUS[!is.na(surv_lt$WGD_INDEX)], group = surv_lt$WGD_INDEX[!is.na(surv_lt$WGD_INDEX)])
gr_tp53 <- cuminc(surv_lt$TIME_FROM_ENTRY_M, surv_lt$STATUS, group = surv_lt$MUT_TP53)
gr_anc <- cuminc(surv_lt$TIME_FROM_ENTRY_M, surv_lt$STATUS, group = surv_lt$ANCESTRY_MODEL)
gr_org <- cuminc(surv_lt$TIME_FROM_ENTRY_M, surv_lt$STATUS, group = surv_lt$ORGAN_STATE_ENTRY)
cif_audit$gray_tests <- list(
  subtype_cns_p = as.numeric(gr_sub$Tests[1, "pv"]),
  subtype_death_p = as.numeric(gr_sub$Tests[2, "pv"]),
  wgd_cns_p = as.numeric(gr_wgd$Tests[1, "pv"]),
  wgd_death_p = as.numeric(gr_wgd$Tests[2, "pv"]),
  tp53_cns_p = as.numeric(gr_tp53$Tests[1, "pv"]),
  tp53_death_p = as.numeric(gr_tp53$Tests[2, "pv"]),
  ancestry_cns_p = as.numeric(gr_anc$Tests[1, "pv"]),
  ancestry_death_p = as.numeric(gr_anc$Tests[2, "pv"]),
  organ_cns_p = as.numeric(gr_org$Tests[1, "pv"]),
  organ_death_p = as.numeric(gr_org$Tests[2, "pv"])
)

# Subtype x Organ & Subtype x WGD grid for MRI Screening NNS Heatmap (Figure 3)
for (s in c("HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "TNBC")) {
  for (o in c("Bone_only", "Lung_visceral", "Liver_visceral", "Liver_and_Lung")) {
    sub <- surv_lt %>% filter(SUBTYPE == s, ORGAN_STATE_ENTRY == o)
    cif_audit$by_subtype_x_organ[[paste0(s, "__", o)]] <- calc_cif_vs_km(sub)
  }
  for (w in c(0, 1)) {
    sub <- surv_lt %>% filter(SUBTYPE == s, WGD_INDEX == w)
    cif_audit$by_subtype_x_wgd[[paste0(s, "__", ifelse(w==1, "WGD+", "WGD-"))]] <- calc_cif_vs_km(sub)
  }
}
# Also Subtype x TP53 x WGD composite high-risk cell table
cif_audit$by_subtype_x_genomic <- list()
surv_lt$GENOMIC_TIER <- ifelse(
  !is.na(surv_lt$WGD_INDEX) & surv_lt$WGD_INDEX == 1 & surv_lt$MUT_TP53 == 1, "WGD+_TP53mut",
  ifelse((!is.na(surv_lt$WGD_INDEX) & surv_lt$WGD_INDEX == 1) | surv_lt$MUT_TP53 == 1, "Single_Hit", "WGD-_TP53wt")
)
for (s in c("HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "TNBC")) {
  for (gt in c("WGD-_TP53wt", "Single_Hit", "WGD+_TP53mut")) {
    sub <- surv_lt %>% filter(SUBTYPE == s, GENOMIC_TIER == gt)
    cif_audit$by_subtype_x_genomic[[paste0(s, "__", gt)]] <- calc_cif_vs_km(sub)
  }
}
results$cif_audit <- cif_audit

# Save full Aalen-Johansen curve points for Figure 1 & Figure 3 plotting
export_aj_curve <- function(df, grp_col, fname) {
  sub <- df[!is.na(df[[grp_col]]), ]
  f_stat <- factor(sub$STATUS, levels = c(0, 1, 2), labels = c("censor", "cns", "death"))
  fml <- as.formula(paste0("Surv(TIME_FROM_ENTRY_M, f_stat) ~ ", grp_col))
  sf <- survfit(fml, data = sub)
  tgrid <- seq(0, 48, by = 1)
  sm <- summary(sf, times = tgrid, extend = TRUE)
  out_df <- data.frame(
    strata = as.character(sm$strata),
    time = sm$time,
    cif_cns = sm$pstate[, 2],
    se_cns = sm$std.err[, 2],
    cif_death = sm$pstate[, 3],
    se_death = sm$std.err[, 3]
  )
  write.csv(out_df, file.path(der_dir, fname), row.names = FALSE)
}
export_aj_curve(surv_lt, "SUBTYPE", "aj_curve_subtype.csv")
export_aj_curve(surv_lt, "WGD_INDEX", "aj_curve_wgd.csv")
export_aj_curve(surv_lt, "ANCESTRY_MODEL", "aj_curve_ancestry.csv")
export_aj_curve(surv_lt, "GENOMIC_TIER", "aj_curve_genomic_tier.csv")

# ==============================================================================
# PART 3: CAUSE-SPECIFIC LEFT-TRUNCATED COX + FINE-GRAY SUBDISTRIBUTION MODELS +
#         ANCESTRY ATTENUATION CASCADE + HIERARCHICAL RIDGE SHRINKAGE (glmnet)
# ==============================================================================
cat("[R 3/6] Fitting Cause-Specific Cox, Fine-Gray crr, and glmnet ridge shrinkage...\n")
md <- surv_lt %>%
  filter(!is.na(WGD_INDEX), !is.na(FGA), !is.na(AGE_PRIMARY)) %>%
  mutate(
    age10 = (AGE_PRIMARY - 50) / 10,
    fga10 = FGA * 10,
    her2_hrp = as.integer(SUBTYPE == "HR+/HER2+"),
    her2_hrn = as.integer(SUBTYPE == "HR-/HER2+"),
    tnbc     = as.integer(SUBTYPE == "TNBC"),
    anc_afr  = as.integer(ANCESTRY_MODEL == "AFR"),
    anc_eas  = as.integer(ANCESTRY_MODEL == "EAS"),
    anc_sas  = as.integer(ANCESTRY_MODEL == "SAS"),
    anc_asj  = as.integer(ANCESTRY_MODEL == "ASJ-EUR"),
    anc_adm  = as.integer(ANCESTRY_MODEL == "ADMIX_OTHER"),
    cns_ev   = as.integer(STATUS == 1),
    dth_ev   = as.integer(STATUS == 2)
  )

# 3A. Nested Ancestry Attenuation Cascade (Left-Truncated Cause-Specific Cox on M1 clock AND Prospective Surveillance-Entry Fine-Gray!)
cs_anc_m0 <- coxph(Surv(ENTRY_M, EXIT_M, cns_ev) ~ anc_afr + anc_eas + anc_sas + anc_asj + anc_adm, data = md)
cs_anc_m1 <- coxph(Surv(ENTRY_M, EXIT_M, cns_ev) ~ anc_afr + anc_eas + anc_sas + anc_asj + anc_adm + age10 + her2_hrp + her2_hrn + tnbc + BONE_ENTRY + LIVER_ENTRY + LUNG_ENTRY + PLEURA_ENTRY, data = md)
cs_anc_m2_wgd <- coxph(Surv(ENTRY_M, EXIT_M, cns_ev) ~ anc_afr + anc_eas + anc_sas + anc_asj + anc_adm + age10 + her2_hrp + her2_hrn + tnbc + BONE_ENTRY + LIVER_ENTRY + LUNG_ENTRY + PLEURA_ENTRY + WGD_INDEX + MUT_TP53 + MUT_GATA3 + MUT_PIK3CA + MUT_ESR1 + MUT_CDH1 + MUT_PTEN + MUT_BRCA1 + MUT_BRCA2 + AMP_ERBB2 + AMP_MYC + AMP_CCND1, data = md)
cs_anc_m3_fga <- coxph(Surv(ENTRY_M, EXIT_M, cns_ev) ~ anc_afr + anc_eas + anc_sas + anc_asj + anc_adm + age10 + her2_hrp + her2_hrn + tnbc + BONE_ENTRY + LIVER_ENTRY + LUNG_ENTRY + PLEURA_ENTRY + WGD_INDEX + fga10 + MUT_TP53 + MUT_GATA3 + MUT_PIK3CA + MUT_ESR1 + MUT_CDH1 + MUT_PTEN + MUT_BRCA1 + MUT_BRCA2 + AMP_ERBB2 + AMP_MYC + AMP_CCND1, data = md)

# Competing non-CNS death cause-specific Cox (full model)
cs_dth_full <- coxph(Surv(ENTRY_M, EXIT_M, dth_ev) ~ anc_afr + anc_eas + anc_sas + anc_asj + anc_adm + age10 + her2_hrp + her2_hrn + tnbc + BONE_ENTRY + LIVER_ENTRY + LUNG_ENTRY + PLEURA_ENTRY + WGD_INDEX + fga10 + MUT_TP53 + MUT_GATA3 + MUT_PIK3CA + MUT_ESR1 + MUT_CDH1 + MUT_PTEN + MUT_BRCA1 + MUT_BRCA2 + AMP_ERBB2 + AMP_MYC + AMP_CCND1, data = md)

# Proportional hazards Schoenfeld check on primary CS model
zph_res <- cox.zph(cs_anc_m2_wgd)
zph_global_p <- as.numeric(zph_res$table["GLOBAL", "p"])

# 3B. Fine-Gray Subdistribution Hazard Models (cmprsk::crr on TIME_FROM_ENTRY_M — zero left truncation bias on surveillance-entry clock!)
fg_vars_m0 <- c("anc_afr", "anc_eas", "anc_sas", "anc_asj", "anc_adm")
fg_vars_m1 <- c(fg_vars_m0, "age10", "her2_hrp", "her2_hrn", "tnbc", "BONE_ENTRY", "LIVER_ENTRY", "LUNG_ENTRY", "PLEURA_ENTRY")
fg_vars_m2 <- c(fg_vars_m1, "WGD_INDEX", "MUT_TP53", "MUT_GATA3", "MUT_PIK3CA", "MUT_ESR1", "MUT_CDH1", "MUT_PTEN", "MUT_BRCA1", "MUT_BRCA2", "AMP_ERBB2", "AMP_MYC", "AMP_CCND1")
fg_vars_m3 <- c(fg_vars_m1, "WGD_INDEX", "fga10", "MUT_TP53", "MUT_GATA3", "MUT_PIK3CA", "MUT_ESR1", "MUT_CDH1", "MUT_PTEN", "MUT_BRCA1", "MUT_BRCA2", "AMP_ERBB2", "AMP_MYC", "AMP_CCND1")

fg_m0 <- crr(md$TIME_FROM_ENTRY_M, md$STATUS, as.matrix(md[, fg_vars_m0]), failcode = 1, cencode = 0)
fg_m1 <- crr(md$TIME_FROM_ENTRY_M, md$STATUS, as.matrix(md[, fg_vars_m1]), failcode = 1, cencode = 0)
fg_m2 <- crr(md$TIME_FROM_ENTRY_M, md$STATUS, as.matrix(md[, fg_vars_m2]), failcode = 1, cencode = 0)
fg_m3 <- crr(md$TIME_FROM_ENTRY_M, md$STATUS, as.matrix(md[, fg_vars_m3]), failcode = 1, cencode = 0)
fg_dth <- crr(md$TIME_FROM_ENTRY_M, md$STATUS, as.matrix(md[, fg_vars_m3]), failcode = 2, cencode = 0)

# 3C. Prospective Entry-Clock Cause-Specific Cox (for direct parity with Fine-Gray & DCA risk score)
cs_entry_m1 <- coxph(Surv(TIME_FROM_ENTRY_M, cns_ev) ~ age10 + her2_hrp + her2_hrn + tnbc + BONE_ENTRY + LIVER_ENTRY + LUNG_ENTRY + PLEURA_ENTRY, data = md)
cs_entry_m2 <- coxph(Surv(TIME_FROM_ENTRY_M, cns_ev) ~ age10 + her2_hrp + her2_hrn + tnbc + BONE_ENTRY + LIVER_ENTRY + LUNG_ENTRY + PLEURA_ENTRY + anc_afr + anc_eas + anc_sas + anc_asj + anc_adm, data = md)
cs_entry_m3 <- coxph(Surv(TIME_FROM_ENTRY_M, cns_ev) ~ age10 + her2_hrp + her2_hrn + tnbc + BONE_ENTRY + LIVER_ENTRY + LUNG_ENTRY + PLEURA_ENTRY + anc_afr + anc_eas + anc_sas + anc_asj + anc_adm + WGD_INDEX + fga10 + MUT_TP53 + MUT_GATA3 + MUT_PIK3CA + MUT_ESR1 + MUT_CDH1 + MUT_PTEN + MUT_BRCA1 + MUT_BRCA2 + AMP_ERBB2 + AMP_MYC + AMP_CCND1, data = md)
lrt_m1_m2 <- as.numeric(anova(cs_entry_m1, cs_entry_m2)[2, "Pr(>|Chi|)"])
lrt_m2_m3 <- as.numeric(anova(cs_entry_m2, cs_entry_m3)[2, "Pr(>|Chi|)"])
lrt_m1_m3 <- as.numeric(anova(cs_entry_m1, cs_entry_m3)[2, "Pr(>|Chi|)"])

# 3D. Hierarchical Ridge-Penalized Shrinkage (glmnet) for Ancestry x Subtype Partial Pooling
cat("[R 3.5/6] Fitting glmnet L2 ridge shrinkage for Ancestry x Subtype strata...\n")
md$anc_sub <- paste0(md$ANCESTRY_MODEL, "__", md$SUBTYPE_3)
x_ridge <- model.matrix(~ age10 + BONE_ENTRY + LIVER_ENTRY + LUNG_ENTRY + PLEURA_ENTRY + WGD_INDEX + fga10 + MUT_TP53 + MUT_GATA3 + SUBTYPE_3 + ANCESTRY_MODEL + anc_sub - 1, data = md)
y_surv <- Surv(md$TIME_FROM_ENTRY_M, md$cns_ev)
cv_ridge <- cv.glmnet(x_ridge, y_surv, family = "cox", alpha = 0, nfolds = 10)
ridge_coefs <- as.matrix(coef(cv_ridge, s = "lambda.min"))
ridge_tbl <- list()
for (rn in rownames(ridge_coefs)) {
  if (grepl("ANCESTRY_MODEL|anc_sub|WGD_INDEX|MUT_TP53|MUT_GATA3", rn)) {
    ridge_tbl[[rn]] <- list(shrunk_log_hr = as.numeric(ridge_coefs[rn, 1]), shrunk_hr = exp(as.numeric(ridge_coefs[rn, 1])))
  }
}

# 3E. Five Pre-Specified Sensitivity Analyses (Table S4)
sens <- list()
# S1: Strictly M1 at sequencing (t_m1 <= 0, pure prospective t=0 -> t_cns)
md_s1 <- md %>% filter(M1_AT_SEQ == 1)
fg_s1 <- crr(md_s1$TIME_FROM_ENTRY_M, md_s1$STATUS, as.matrix(md_s1[, fg_vars_m2]), failcode = 1, cencode = 0)
sens$m1_at_seq_only <- list(n = nrow(md_s1), cns_events = sum(md_s1$STATUS == 1), fine_gray = tidy_crr(fg_s1, fg_vars_m2))

# S2: Strictly No Prior Medications to MSK (zero referral-delay bias)
md_s2 <- md %>% filter(NO_PRIOR_MED == 1)
fg_s2 <- crr(md_s2$TIME_FROM_ENTRY_M, md_s2$STATUS, as.matrix(md_s2[, fg_vars_m2]), failcode = 1, cencode = 0)
sens$no_prior_med_to_msk <- list(n = nrow(md_s2), cns_events = sum(md_s2$STATUS == 1), fine_gray = tidy_crr(fg_s2, fg_vars_m2))

# S3: Strictly FACETS_QC == "Pass"
md_s3 <- md %>% filter(FACETS_QC == "Pass")
fg_s3 <- crr(md_s3$TIME_FROM_ENTRY_M, md_s3$STATUS, as.matrix(md_s3[, fg_vars_m2]), failcode = 1, cencode = 0)
sens$facets_qc_pass <- list(n = nrow(md_s3), cns_events = sum(md_s3$STATUS == 1), fine_gray = tidy_crr(fg_s3, fg_vars_m2))

# S4: Patient-level Ever-WGD (1,642/4,550) instead of index-sample WGD
md_s4 <- surv_lt %>% filter(!is.na(WGD_EVER), !is.na(FGA), !is.na(AGE_PRIMARY)) %>%
  mutate(
    age10 = (AGE_PRIMARY - 50) / 10, fga10 = FGA * 10,
    her2_hrp = as.integer(SUBTYPE == "HR+/HER2+"), her2_hrn = as.integer(SUBTYPE == "HR-/HER2+"), tnbc = as.integer(SUBTYPE == "TNBC"),
    anc_afr = as.integer(ANCESTRY_MODEL == "AFR"), anc_eas = as.integer(ANCESTRY_MODEL == "EAS"), anc_sas = as.integer(ANCESTRY_MODEL == "SAS"),
    anc_asj = as.integer(ANCESTRY_MODEL == "ASJ-EUR"), anc_adm = as.integer(ANCESTRY_MODEL == "ADMIX_OTHER"),
    WGD_INDEX = WGD_EVER
  )
fg_s4 <- crr(md_s4$TIME_FROM_ENTRY_M, md_s4$STATUS, as.matrix(md_s4[, fg_vars_m2]), failcode = 1, cencode = 0)
sens$ever_wgd_definition <- list(n = nrow(md_s4), cns_events = sum(md_s4$STATUS == 1), fine_gray = tidy_crr(fg_s4, fg_vars_m2))

# S5: Strictly Incident M1 post-sequencing (T_M1 > 0, zero pre-seq survival selection)
md_s5 <- md %>% filter(M1_AT_SEQ == 0)
fg_s5 <- crr(md_s5$TIME_FROM_ENTRY_M, md_s5$STATUS, as.matrix(md_s5[, c("anc_afr","anc_eas","age10","her2_hrp","her2_hrn","tnbc","BONE_ENTRY","LIVER_ENTRY","LUNG_ENTRY","WGD_INDEX","MUT_TP53","MUT_GATA3")]), failcode = 1, cencode = 0)
sens$incident_m1_post_seq <- list(n = nrow(md_s5), cns_events = sum(md_s5$STATUS == 1), fine_gray = tidy_crr(fg_s5, c("anc_afr","anc_eas","age10","her2_hrp","her2_hrn","tnbc","BONE_ENTRY","LIVER_ENTRY","LUNG_ENTRY","WGD_INDEX","MUT_TP53","MUT_GATA3")))

results$regression_models <- list(
  n_complete = nrow(md),
  cns_events = sum(md$STATUS == 1),
  comp_deaths = sum(md$STATUS == 2),
  cause_specific_lt = list(
    m0_ancestry_only = tidy_cox(cs_anc_m0),
    m1_plus_clinical = tidy_cox(cs_anc_m1),
    m2_plus_wgd_panel = tidy_cox(cs_anc_m2_wgd),
    m3_plus_wgd_fga_panel = tidy_cox(cs_anc_m3_fga),
    competing_death_full = tidy_cox(cs_dth_full),
    schoenfeld_global_p = zph_global_p
  ),
  fine_gray_entry = list(
    m0_ancestry_only = tidy_crr(fg_m0, fg_vars_m0),
    m1_plus_clinical = tidy_crr(fg_m1, fg_vars_m1),
    m2_plus_wgd_panel = tidy_crr(fg_m2, fg_vars_m2),
    m3_plus_wgd_fga_panel = tidy_crr(fg_m3, fg_vars_m3),
    competing_death_full = tidy_crr(fg_dth, fg_vars_m3)
  ),
  incremental_lrt_entry_clock = list(
    m1_clinical_c = tidy_cox(cs_entry_m1)$concordance,
    m2_plus_ancestry_c = tidy_cox(cs_entry_m2)$concordance,
    m3_plus_wgd_genomics_c = tidy_cox(cs_entry_m3)$concordance,
    lrt_p_m1_to_m2 = lrt_m1_m2,
    lrt_p_m2_to_m3 = lrt_m2_m3,
    lrt_p_m1_to_m3 = lrt_m1_m3
  ),
  hierarchical_ridge_glmnet = list(
    lambda_min = as.numeric(cv_ridge$lambda.min),
    lambda_1se = as.numeric(cv_ridge$lambda.1se),
    shrunk_terms = ridge_tbl
  ),
  sensitivity_analyses = sens
)

# ==============================================================================
# PART 4: AIM 2 — DUAL-CLOCK (T_CNS & LEAD-TIME-IMMUNE T_M1) + OVERLAP WEIGHTING
#         + NEGATIVE-ERA CONTROL (TNBC) + TIME-VARYING THERAPY + ANCESTRY EQUITY
# ==============================================================================
cat("[R 4/6] Running Dual-Clock (T_CNS & T_M1) + Overlap-Weighted Era Evolution models...\n")
cns_era <- cns_era %>%
  mutate(
    age10 = (ifelse(is.na(AGE_PRIMARY), median(AGE_PRIMARY, na.rm = TRUE), AGE_PRIMARY) - 55) / 10,
    era_fac = factor(ERA, levels = c("Early_2014_2017", "Transition_2017_2020", "Modern_2021_2023")),
    era_modern_bin = as.integer(ERA == "Modern_2021_2023"),
    era_post2017_bin = as.integer(ERA != "Early_2014_2017"),
    sub3 = factor(SUBTYPE_3, levels = c("HER2+", "HR+/HER2-", "TNBC"))
  )

# Helper: Left-truncated KM summary by era within subtype + Multivariable Cox + Overlap Weighting (Modern vs Early)
run_era_block <- function(df_sub, time_prefix = "tcns") {
  out <- list(n = nrow(df_sub), deaths = sum(df_sub$OS_EVENT == 1), by_era = list())
  for (er in c("Early_2014_2017", "Transition_2017_2020", "Modern_2021_2023")) {
    g <- df_sub %>% filter(ERA == er)
    sf <- survfit(Surv(ENTRY_M, EXIT_M, OS_EVENT) ~ 1, data = g)
    med <- as.numeric(summary(sf)$table["median"])
    med_lo <- as.numeric(summary(sf)$table["0.95LCL"])
    med_hi <- as.numeric(summary(sf)$table["0.95UCL"])
    s12 <- summary(sf, times = 12, extend = TRUE)
    s24 <- summary(sf, times = 24, extend = TRUE)
    out$by_era[[er]] <- list(
      n = nrow(g),
      deaths = sum(g$OS_EVENT == 1),
      median_m = med, median_lo = med_lo, median_hi = med_hi,
      os12 = as.numeric(s12$surv[1]), os12_lo = as.numeric(s12$lower[1]), os12_hi = as.numeric(s12$upper[1]),
      os24 = as.numeric(s24$surv[1]), os24_lo = as.numeric(s24$lower[1]), os24_hi = as.numeric(s24$upper[1])
    )
  }
  # Multivariable adjusted Cox
  if (time_prefix == "tcns") {
    fit_mv <- coxph(Surv(ENTRY_M, EXIT_M, OS_EVENT) ~ era_fac + age10 + PRIOR_MED_BIN + N_AGENTS_PRE_SEQ + VISC_AT_CNS + MET_SAMPLE + RT_PERI_CNS, data = df_sub)
    # Overlap Weighting comparing Modern (2021-2023) vs Early (2014-2017)
    g2 <- df_sub %>% filter(ERA %in% c("Early_2014_2017", "Modern_2021_2023")) %>%
      mutate(tr = as.integer(ERA == "Modern_2021_2023"))
    ps_mod <- glm(tr ~ age10 + PRIOR_MED_BIN + N_AGENTS_PRE_SEQ + VISC_AT_CNS + MET_SAMPLE + RT_PERI_CNS, data = g2, family = binomial())
    ps <- pmin(pmax(predict(ps_mod, type = "response"), 0.02), 0.98)
    g2$ow <- ifelse(g2$tr == 1, 1 - ps, ps)
    # Check max SMD before & after OW
    covs_smd <- c("age10", "PRIOR_MED_BIN", "N_AGENTS_PRE_SEQ", "VISC_AT_CNS", "MET_SAMPLE", "RT_PERI_CNS")
    smd_pre <- sapply(covs_smd, function(v) {
      x1 <- g2[[v]][g2$tr == 1]; x0 <- g2[[v]][g2$tr == 0]
      abs(mean(x1) - mean(x0)) / sqrt((var(x1) + var(x0)) / 2 + 1e-8)
    })
    smd_post <- sapply(covs_smd, function(v) {
      w1 <- g2$ow[g2$tr == 1]; x1 <- g2[[v]][g2$tr == 1]
      w0 <- g2$ow[g2$tr == 0]; x0 <- g2[[v]][g2$tr == 0]
      m1 <- sum(w1 * x1) / sum(w1); m0 <- sum(w0 * x0) / sum(w0)
      v1 <- sum(w1 * (x1 - m1)^2) / sum(w1); v0 <- sum(w0 * (x0 - m0)^2) / sum(w0)
      abs(m1 - m0) / sqrt((v1 + v0) / 2 + 1e-8)
    })
    fit_ow <- coxph(Surv(ENTRY_M, EXIT_M, OS_EVENT) ~ tr, data = g2, weights = ow, cluster = PATIENT_ID)
    out$mv_cox <- tidy_cox(fit_mv)
    out$ow_modern_vs_early <- list(
      n_early = sum(g2$tr == 0), n_modern = sum(g2$tr == 1),
      max_smd_pre = max(smd_pre), max_smd_post = max(smd_post),
      cox = tidy_cox(fit_ow)
    )
  } else {
    fit_mv <- coxph(Surv(ENTRY_M, EXIT_M, OS_EVENT) ~ era_fac + age10 + PRIOR_MED_BIN + N_AGENTS_PRE_SEQ + VISC_AT_M1 + MET_SAMPLE, data = df_sub)
    out$mv_cox <- tidy_cox(fit_mv)
  }
  out
}

era_res <- list(
  t_cns_by_subtype = list(
    ALL = run_era_block(cns_era, "tcns"),
    HER2_pos = run_era_block(cns_era %>% filter(SUBTYPE_3 == "HER2+"), "tcns"),
    HR_pos_HER2_neg = run_era_block(cns_era %>% filter(SUBTYPE_3 == "HR+/HER2-"), "tcns"),
    TNBC = run_era_block(cns_era %>% filter(SUBTYPE_3 == "TNBC"), "tcns")
  )
)

# Formal Era x Subtype interaction on T_CNS
fit_tcns_main <- coxph(Surv(ENTRY_M, EXIT_M, OS_EVENT) ~ era_fac + sub3 + age10 + PRIOR_MED_BIN + N_AGENTS_PRE_SEQ + VISC_AT_CNS + MET_SAMPLE + RT_PERI_CNS, data = cns_era)
fit_tcns_int  <- coxph(Surv(ENTRY_M, EXIT_M, OS_EVENT) ~ era_fac * sub3 + age10 + PRIOR_MED_BIN + N_AGENTS_PRE_SEQ + VISC_AT_CNS + MET_SAMPLE + RT_PERI_CNS, data = cns_era)
era_res$t_cns_era_x_subtype_interaction_p <- as.numeric(anova(fit_tcns_main, fit_tcns_int)[2, "Pr(>|Chi|)"])

# Strictly post-sequencing CNS onset sensitivity (T_CNS > 0, zero pre-seq selection bias!)
cns_post <- cns_era %>% filter(CNS_POST_SEQ == 1)
era_res$t_cns_post_seq_only <- list(
  HER2_pos = run_era_block(cns_post %>% filter(SUBTYPE_3 == "HER2+"), "tcns"),
  HR_pos_HER2_neg = run_era_block(cns_post %>% filter(SUBTYPE_3 == "HR+/HER2-"), "tcns"),
  TNBC = run_era_block(cns_post %>% filter(SUBTYPE_3 == "TNBC"), "tcns")
)

# T_M1 Lead-Time-Immune Clock (ALL Canonical M1 patients in MSK-CHORD, N=3,758)
m1_era <- m1_era %>%
  mutate(
    age10 = (ifelse(is.na(AGE_PRIMARY), median(AGE_PRIMARY, na.rm = TRUE), AGE_PRIMARY) - 55) / 10,
    era_fac = factor(ERA, levels = c("Early_2014_2017", "Transition_2017_2020", "Modern_2021_2023")),
    sub3 = factor(SUBTYPE_3, levels = c("HER2+", "HR+/HER2-", "TNBC"))
  )

era_res$t_m1_by_subtype <- list(
  ALL = run_era_block(m1_era, "tm1"),
  HER2_pos = run_era_block(m1_era %>% filter(SUBTYPE_3 == "HER2+"), "tm1"),
  HR_pos_HER2_neg = run_era_block(m1_era %>% filter(SUBTYPE_3 == "HR+/HER2-"), "tm1"),
  TNBC = run_era_block(m1_era %>% filter(SUBTYPE_3 == "TNBC"), "tm1")
)

# Lead-time-immune Time-Dependent CNS x Era Multi-State Cox on T_M1 clock!
# Splits each M1 patient's follow-up at CNS_OFFSET_M into pre-CNS (cns_td=0) and post-CNS (cns_td=1)
tv_m1_rows <- list()
idx <- 1
for (i in seq_len(nrow(m1_era))) {
  r <- m1_era[i, ]
  ent <- r$ENTRY_M; ex <- r$EXIT_M; ev <- r$OS_EVENT; tc <- r$CNS_OFFSET_M
  if (is.na(tc) || tc >= ex) {
    tv_m1_rows[[idx]] <- data.frame(id = r$PATIENT_ID, start = ent, stop = ex, event = ev, cns_td = 0, ERA = r$ERA, SUBTYPE_3 = r$SUBTYPE_3, age10 = r$age10, PRIOR_MED_BIN = r$PRIOR_MED_BIN, N_AGENTS_PRE_SEQ = r$N_AGENTS_PRE_SEQ, VISC_AT_M1 = r$VISC_AT_M1, MET_SAMPLE = r$MET_SAMPLE)
    idx <- idx + 1
  } else if (tc <= ent) {
    tv_m1_rows[[idx]] <- data.frame(id = r$PATIENT_ID, start = ent, stop = ex, event = ev, cns_td = 1, ERA = r$ERA, SUBTYPE_3 = r$SUBTYPE_3, age10 = r$age10, PRIOR_MED_BIN = r$PRIOR_MED_BIN, N_AGENTS_PRE_SEQ = r$N_AGENTS_PRE_SEQ, VISC_AT_M1 = r$VISC_AT_M1, MET_SAMPLE = r$MET_SAMPLE)
    idx <- idx + 1
  } else {
    tv_m1_rows[[idx]] <- data.frame(id = r$PATIENT_ID, start = ent, stop = tc, event = 0, cns_td = 0, ERA = r$ERA, SUBTYPE_3 = r$SUBTYPE_3, age10 = r$age10, PRIOR_MED_BIN = r$PRIOR_MED_BIN, N_AGENTS_PRE_SEQ = r$N_AGENTS_PRE_SEQ, VISC_AT_M1 = r$VISC_AT_M1, MET_SAMPLE = r$MET_SAMPLE)
    idx <- idx + 1
    tv_m1_rows[[idx]] <- data.frame(id = r$PATIENT_ID, start = tc, stop = ex, event = ev, cns_td = 1, ERA = r$ERA, SUBTYPE_3 = r$SUBTYPE_3, age10 = r$age10, PRIOR_MED_BIN = r$PRIOR_MED_BIN, N_AGENTS_PRE_SEQ = r$N_AGENTS_PRE_SEQ, VISC_AT_M1 = r$VISC_AT_M1, MET_SAMPLE = r$MET_SAMPLE)
    idx <- idx + 1
  }
}
tv_m1 <- bind_rows(tv_m1_rows) %>%
  mutate(era_fac = factor(ERA, levels = c("Early_2014_2017", "Transition_2017_2020", "Modern_2021_2023")))

era_res$t_m1_time_dependent_cns <- list()
for (s3 in c("HER2+", "HR+/HER2-", "TNBC")) {
  sub <- tv_m1 %>% filter(SUBTYPE_3 == s3)
  fit_td <- coxph(Surv(start, stop, event) ~ cns_td * era_fac + age10 + PRIOR_MED_BIN + N_AGENTS_PRE_SEQ + VISC_AT_M1 + MET_SAMPLE, data = sub, cluster = id)
  fit_td_no_int <- coxph(Surv(start, stop, event) ~ cns_td + era_fac + age10 + PRIOR_MED_BIN + N_AGENTS_PRE_SEQ + VISC_AT_M1 + MET_SAMPLE, data = sub, cluster = id)
  # Also compute post-CNS era HR directly inside the T_M1 clock (cns_td==1 intervals!)
  sub_post <- sub %>% filter(cns_td == 1)
  fit_post_tm1 <- coxph(Surv(start, stop, event) ~ era_fac + age10 + PRIOR_MED_BIN + N_AGENTS_PRE_SEQ + VISC_AT_M1 + MET_SAMPLE, data = sub_post)
  era_res$t_m1_time_dependent_cns[[s3]] <- list(
    cns_hazard_and_era = tidy_cox(fit_td),
    post_cns_on_tm1_clock = tidy_cox(fit_post_tm1)
  )
}

# Time-varying receipt of Tucatinib / T-DXd in HER2+ CNS & Sacituzumab in TNBC CNS (zero immortal-time bias)
run_tv_drug <- function(df_sub, drug_col) {
  rows <- list(); k <- 1
  for (i in seq_len(nrow(df_sub))) {
    r <- df_sub[i, ]
    ent <- r$ENTRY_M; ex <- r$EXIT_M; ev <- r$OS_EVENT
    td <- ifelse(is.na(r[[drug_col]]), Inf, (r[[drug_col]] - r$T_CNS) / 30.4375)
    if (td <= ent) {
      rows[[k]] <- data.frame(id = r$PATIENT_ID, start = ent, stop = ex, event = ev, tx_td = 1, age10 = r$age10, PRIOR_MED_BIN = r$PRIOR_MED_BIN, N_AGENTS_PRE_SEQ = r$N_AGENTS_PRE_SEQ, VISC_AT_CNS = r$VISC_AT_CNS, RT_PERI_CNS = r$RT_PERI_CNS)
      k <- k + 1
    } else if (td < ex) {
      rows[[k]] <- data.frame(id = r$PATIENT_ID, start = ent, stop = td, event = 0, tx_td = 0, age10 = r$age10, PRIOR_MED_BIN = r$PRIOR_MED_BIN, N_AGENTS_PRE_SEQ = r$N_AGENTS_PRE_SEQ, VISC_AT_CNS = r$VISC_AT_CNS, RT_PERI_CNS = r$RT_PERI_CNS)
      k <- k + 1
      rows[[k]] <- data.frame(id = r$PATIENT_ID, start = td, stop = ex, event = ev, tx_td = 1, age10 = r$age10, PRIOR_MED_BIN = r$PRIOR_MED_BIN, N_AGENTS_PRE_SEQ = r$N_AGENTS_PRE_SEQ, VISC_AT_CNS = r$VISC_AT_CNS, RT_PERI_CNS = r$RT_PERI_CNS)
      k <- k + 1
    } else {
      rows[[k]] <- data.frame(id = r$PATIENT_ID, start = ent, stop = ex, event = ev, tx_td = 0, age10 = r$age10, PRIOR_MED_BIN = r$PRIOR_MED_BIN, N_AGENTS_PRE_SEQ = r$N_AGENTS_PRE_SEQ, VISC_AT_CNS = r$VISC_AT_CNS, RT_PERI_CNS = r$RT_PERI_CNS)
      k <- k + 1
    }
  }
  tvd <- bind_rows(rows)
  fit <- coxph(Surv(start, stop, event) ~ tx_td + age10 + PRIOR_MED_BIN + N_AGENTS_PRE_SEQ + VISC_AT_CNS + RT_PERI_CNS, data = tvd, cluster = id)
  list(n_patients = nrow(df_sub), n_exposed = sum(!is.na(df_sub[[drug_col]])), cox = tidy_cox(fit))
}

era_res$time_varying_therapy <- list(
  her2_cns_tucatinib_or_tdxd = run_tv_drug(cns_era %>% filter(SUBTYPE_3 == "HER2+"), "T_HER2_CNSPEN"),
  her2_cns_tucatinib_only = run_tv_drug(cns_era %>% filter(SUBTYPE_3 == "HER2+"), "T_TUCATINIB"),
  tnbc_cns_sacituzumab = run_tv_drug(cns_era %>% filter(SUBTYPE_3 == "TNBC"), "T_SACITUZUMAB")
)

# Genetic Ancestry Equity in Post-CNS OS (linked CNS cohort, N=1,348)
cns_linked <- cns_era %>% filter(IN_MSK50K == 1, !is.na(ANCESTRY_MODEL)) %>%
  mutate(
    anc_fac = factor(ANCESTRY_MODEL, levels = c("nonASJ-EUR", "ASJ-EUR", "AFR", "EAS", "SAS", "ADMIX_OTHER")),
    sub3 = factor(SUBTYPE_3, levels = c("HR+/HER2-", "HER2+", "TNBC"))
  )
fit_anc_os_raw <- coxph(Surv(ENTRY_M, EXIT_M, OS_EVENT) ~ anc_fac, data = cns_linked)
fit_anc_os_adj <- coxph(Surv(ENTRY_M, EXIT_M, OS_EVENT) ~ anc_fac + sub3 + era_fac + age10 + VISC_AT_CNS + WGD_INDEX + MUT_TP53 + RT_PERI_CNS, data = cns_linked %>% filter(!is.na(WGD_INDEX)))
era_res$ancestry_post_cns_os <- list(
  n = nrow(cns_linked), deaths = sum(cns_linked$OS_EVENT == 1),
  unadjusted = tidy_cox(fit_anc_os_raw),
  adjusted = tidy_cox(fit_anc_os_adj)
)
# Export KM survival curves for Figure 4 (T_CNS & T_M1 by Subtype x Era)
export_km_era <- function(df, fname) {
  rows <- list(); k <- 1
  tgrid <- seq(0, 48, by = 1)
  for (s3 in c("HER2+", "HR+/HER2-", "TNBC")) {
    for (er in c("Early_2014_2017", "Transition_2017_2020", "Modern_2021_2023")) {
      g <- df %>% filter(SUBTYPE_3 == s3, ERA == er)
      sf <- survfit(Surv(ENTRY_M, EXIT_M, OS_EVENT) ~ 1, data = g)
      sm <- summary(sf, times = tgrid, extend = TRUE)
      rows[[k]] <- data.frame(subtype = s3, era = er, time = sm$time, surv = sm$surv, lo = sm$lower, hi = sm$upper, n_risk = sm$n.risk)
      k <- k + 1
    }
  }
  write.csv(bind_rows(rows), file.path(der_dir, fname), row.names = FALSE)
}
export_km_era(cns_era, "km_era_tcns.csv")
export_km_era(m1_era, "km_era_tm1.csv")

results$therapeutic_era <- era_res

# ==============================================================================
# PART 5: 5-FOLD CROSS-VALIDATED RISK PREDICTIONS FOR DCA / CALIBRATION (EXPORTED FOR PYTHON)
# ==============================================================================
cat("[R 5/6] Generating 5-fold cross-validated competing-risk 12m/24m predicted CNS probabilities...\n")
md_cv <- md %>% mutate(fold = sample(rep(1:5, length.out = n())))
pred_12_m1 <- pred_24_m1 <- rep(NA_real_, nrow(md_cv))
pred_12_m2 <- pred_24_m2 <- rep(NA_real_, nrow(md_cv))
pred_12_m3 <- pred_24_m3 <- rep(NA_real_, nrow(md_cv))

# Helper: compute cause-specific competing risk cumulative incidence at t=12, 24 from paired CS Cox models (CNS + Death)
predict_cif_cs <- function(fit_cns, fit_dth, newdata, eval_times = c(12, 24)) {
  bh1 <- basehaz(fit_cns, centered = FALSE)
  bh2 <- basehaz(fit_dth, centered = FALSE)
  lp1 <- as.numeric(predict(fit_cns, newdata = newdata, type = "lp", reference = "zero"))
  lp2 <- as.numeric(predict(fit_dth, newdata = newdata, type = "lp", reference = "zero"))
  # Merge unique event times up to max(eval_times)
  t_all <- sort(unique(c(bh1$time, bh2$time)))
  t_all <- t_all[t_all > 0 & t_all <= max(eval_times) + 0.5]
  H1 <- approx(c(0, bh1$time), c(0, bh1$hazard), xout = t_all, method = "constant", f = 0, rule = 2)$y
  H2 <- approx(c(0, bh2$time), c(0, bh2$hazard), xout = t_all, method = "constant", f = 0, rule = 2)$y
  dH1 <- diff(c(0, H1))
  dH2 <- diff(c(0, H2))
  n_new <- nrow(newdata)
  out_mat <- matrix(0, nrow = n_new, ncol = length(eval_times))
  for (j in seq_len(n_new)) {
    eh1 <- exp(lp1[j]); eh2 <- exp(lp2[j])
    cum_H_prev <- c(0, head(H1 * eh1 + H2 * eh2, -1))
    S_prev <- exp(-cum_H_prev)
    inc1 <- S_prev * (dH1 * eh1)
    cif_vec <- cumsum(inc1)
    for (ti in seq_along(eval_times)) {
      idx_t <- max(which(t_all <= eval_times[ti]), 1)
      out_mat[j, ti] <- min(max(cif_vec[idx_t], 0), 1)
    }
  }
  out_mat
}

fml_m1 <- "~ age10 + her2_hrp + her2_hrn + tnbc + BONE_ENTRY + LIVER_ENTRY + LUNG_ENTRY + PLEURA_ENTRY"
fml_m2 <- paste0(fml_m1, " + anc_afr + anc_eas + anc_sas + anc_asj + anc_adm")
fml_m3 <- paste0(fml_m2, " + WGD_INDEX + fga10 + MUT_TP53 + MUT_GATA3 + MUT_PIK3CA + MUT_ESR1 + MUT_CDH1 + MUT_PTEN + MUT_BRCA1 + MUT_BRCA2 + AMP_ERBB2 + AMP_MYC + AMP_CCND1")

for (k in 1:5) {
  tr <- md_cv %>% filter(fold != k)
  va <- md_cv %>% filter(fold == k)
  idx_va <- which(md_cv$fold == k)
  for (spec in list(list("m1", fml_m1), list("m2", fml_m2), list("m3", fml_m3))) {
    nm <- spec[[1]]; fm <- spec[[2]]
    f1 <- coxph(as.formula(paste0("Surv(TIME_FROM_ENTRY_M, cns_ev) ", fm)), data = tr)
    f2 <- coxph(as.formula(paste0("Surv(TIME_FROM_ENTRY_M, dth_ev) ", fm)), data = tr)
    pr <- predict_cif_cs(f1, f2, va, c(12, 24))
    if (nm == "m1") { pred_12_m1[idx_va] <- pr[, 1]; pred_24_m1[idx_va] <- pr[, 2] }
    if (nm == "m2") { pred_12_m2[idx_va] <- pr[, 1]; pred_24_m2[idx_va] <- pr[, 2] }
    if (nm == "m3") { pred_12_m3[idx_va] <- pr[, 1]; pred_24_m3[idx_va] <- pr[, 2] }
  }
}

cv_out <- md_cv %>%
  select(PATIENT_ID, SUBTYPE, SUBTYPE_3, ANCESTRY_MODEL, ORGAN_STATE_ENTRY, WGD_INDEX, FGA, MUT_TP53, MUT_GATA3, TIME_FROM_ENTRY_M, STATUS, fold) %>%
  mutate(
    pred12_m1 = pred_12_m1, pred24_m1 = pred_24_m1,
    pred12_m2 = pred_12_m2, pred24_m2 = pred_24_m2,
    pred12_m3 = pred_12_m3, pred24_m3 = pred_24_m3
  )
write.csv(cv_out, file.path(der_dir, "cv_competing_risk_predictions.csv"), row.names = FALSE)

# Also save frozen somatic risk score coefficients (parsimonious clinical-genomic score for external transportability!)
# Score trained strictly on MSK linked surveillance cohort using variables available across non-MSK external cohorts:
# TP53 (+), GATA3 (-), PIK3CA (+), MYC amp (+), CCND1 amp (+), ERBB2 amp (+), PTEN (-/+) -> exact Cox log-HRs
fit_ext_genomic <- coxph(Surv(TIME_FROM_ENTRY_M, cns_ev) ~ MUT_TP53 + MUT_GATA3 + MUT_PIK3CA + MUT_CDH1 + MUT_PTEN + AMP_MYC + AMP_ERBB2 + AMP_CCND1, data = md)
results$external_transport_genomic_weights <- tidy_cox(fit_ext_genomic)

# Write JSON
cat("[R 6/6] Saving r_core_results.json...\n")
write_json(results, file.path(res_dir, "r_core_results.json"), auto_unbox = TRUE, pretty = TRUE, digits = 6)
cat("[DONE] R core analysis complete.\n")
