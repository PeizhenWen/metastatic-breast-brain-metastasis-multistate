#!/usr/bin/env Rscript
# Secondary estimators for the day-30 landmark cohort:
# Fine-Gray subdistribution hazards, Schoenfeld global test, ridge cause-specific Cox.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("Usage: 07b_finegray_ridge_ph.R model_matrix.csv outcomes.csv out.json")
mm_path <- args[[1]]
oc_path <- args[[2]]
out_path <- args[[3]]

suppressPackageStartupMessages({
  library(cmprsk)
  library(survival)
  library(glmnet)
  library(jsonlite)
})

mm <- read.csv(mm_path, stringsAsFactors = FALSE)
oc <- read.csv(oc_path, stringsAsFactors = FALSE)
cov_cols <- setdiff(names(mm), c("time", "status", "PATIENT_ID"))
cov_cols <- cov_cols[vapply(cov_cols, function(v) length(unique(mm[[v]])) > 1, logical(1))]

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
  list(
    n = unbox(fit$n),
    events = unbox(fit$nevent),
    concordance = unbox(as.numeric(sm$concordance[1])),
    terms = terms
  )
}

out <- list()

# Cause-specific Cox (competing death censored) for cross-check against Python
event_cns <- as.integer(mm$status == 1)
fml <- as.formula(paste("Surv(time, event_cns) ~", paste(cov_cols, collapse = " + ")))
fit_cs <- coxph(fml, data = mm, ties = "efron")
out$cause_specific_r <- tidy_cox(fit_cs)
zph <- cox.zph(fit_cs, transform = "rank")
zt <- as.data.frame(zph$table)
zt$term <- rownames(zph$table)
ph_terms <- list()
for (i in seq_len(nrow(zt))) {
  ph_terms[[zt$term[i]]] <- list(
    chisq = unbox(as.numeric(zt$chisq[i])),
    df = unbox(as.numeric(zt$df[i])),
    p = unbox(as.numeric(zt$p[i]))
  )
}
out$schoenfeld <- list(transform = unbox("rank"), terms = ph_terms)

# Fine-Gray
fg_ok <- TRUE
fg_err <- NULL
fg <- NULL
tryCatch({
  fg <- crr(ftime = mm$time, fstatus = mm$status, cov1 = as.matrix(mm[, cov_cols]), failcode = 1, cencode = 0)
}, error = function(e) {
  fg_ok <<- FALSE
  fg_err <<- conditionMessage(e)
})
if (fg_ok) {
  sm <- summary(fg)
  terms <- list()
  for (i in seq_along(cov_cols)) {
    terms[[cov_cols[i]]] <- list(
      coef = unbox(as.numeric(sm$coef[i, "coef"])),
      shr = unbox(as.numeric(sm$conf.int[i, "exp(coef)"])),
      lo = unbox(as.numeric(sm$conf.int[i, "2.5%"])),
      hi = unbox(as.numeric(sm$conf.int[i, "97.5%"])),
      p = unbox(as.numeric(sm$coef[i, "p-value"]))
    )
  }
  out$fine_gray <- list(n = unbox(as.integer(nrow(mm))), converged = unbox(TRUE), terms = terms)
} else {
  out$fine_gray <- list(converged = unbox(FALSE), error = unbox(fg_err))
}

# Gray test by subtype on the full landmark cohort
gray_ok <- TRUE
gray_err <- NULL
tryCatch({
  ci <- cuminc(oc$time, oc$status, oc$subtype, cencode = 0)
  tests <- ci$Tests
  gterms <- list()
  if (!is.null(tests)) {
    for (i in seq_len(nrow(tests))) {
      gterms[[rownames(tests)[i]]] <- list(
        stat = unbox(as.numeric(tests[i, "stat"])),
        df = unbox(as.numeric(tests[i, "df"])),
        p = unbox(as.numeric(tests[i, "pv"]))
      )
    }
  }
  out$gray_subtype <- list(converged = unbox(TRUE), terms = gterms)
}, error = function(e) {
  gray_ok <<- FALSE
  gray_err <<- conditionMessage(e)
})
if (!gray_ok) out$gray_subtype <- list(converged = unbox(FALSE), error = unbox(gray_err))

# Ridge cause-specific Cox (glmnet), lambda.1se and lambda.min
set.seed(20261214)
x <- as.matrix(mm[, cov_cols])
y <- Surv(mm$time, event_cns)
cv <- cv.glmnet(x, y, family = "cox", alpha = 0, nfolds = 5, standardize = TRUE)
coef_at <- function(s) {
  cc <- as.matrix(coef(cv, s = s))
  vals <- as.numeric(cc[, 1])
  names(vals) <- rownames(cc)
  vals <- vals[cov_cols]
  lapply(vals, function(v) unbox(as.numeric(v)))
}
out$ridge <- list(
  lambda_1se = unbox(as.numeric(cv$lambda.1se)),
  lambda_min = unbox(as.numeric(cv$lambda.min)),
  coef_1se = coef_at("lambda.1se"),
  coef_min = coef_at("lambda.min")
)

write_json(out, out_path, auto_unbox = FALSE, pretty = TRUE, digits = 8, na = "null")
cat("[R] wrote", out_path, "\n")
