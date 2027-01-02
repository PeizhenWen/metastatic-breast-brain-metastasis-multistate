#!/usr/bin/env python3
"""
Generate publication-grade vector PDFs (Figures 1-5)
and 300-DPI PNG supplementary figures (Figures S1-S3) for Study (Round 2).
- Publication lowercase bold panel labels (a, b, c, d) across all 8 figures
- Aligned panel-title vertical baselines across every multi-panel row
- Reordered Figure 3 (a: Discrimination -> b: Calibration -> c: Decision curve)
- Reorganized Figure S2 (a: Fine-Gray M2 vs M3 -> b: Piecewise 12-mo hazards)
  and Figure S3 (a: Covariate balance Love plot -> b: RMST horizon & subtype sensitivity)
- Widened Figure 5c left xlim (0.08) for crisp HR+/HER2- CI clearance
- Zero gridlines, 100% embedded TrueType Times New Roman (Type 3 = 0), exact 170.0 mm width
"""
import importlib.util
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "mathtext.bfit": "Times New Roman:italic:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.grid": False,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.8,
})

BASE = Path(__file__).resolve().parents[2]
RES = BASE / "_WORK/03_results"
UPG = BASE / "results"
PDF_DIR = UPG / "figures/pdf"
SUPP_DIR = UPG / "figures/supp_png"

W_IN = 170.0 / 25.4  # Exact 170.0 mm single-page width

SUBTYPE_ORDER = ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "TNBC"]
SUBTYPE_LABEL = {
    "HR+/HER2-": "HR+/HER2\u2212",
    "HR+/HER2+": "HR+/HER2+",
    "HR-/HER2+": "HR\u2212/HER2+",
    "TNBC": "TNBC",
}
SUBTYPE_COLOR = {
    "HR+/HER2-": "#0072B2",
    "HR+/HER2+": "#E69F00",
    "HR-/HER2+": "#CC79A7",
    "TNBC": "#D55E00",
}
ERA_ORDER = ["Early_2014_2017", "Transition_2017_2020", "Modern_2021_2023"]
ERA_LABEL = {
    "Early_2014_2017": "2014\u20132017 (IMPACT341/410)",
    "Transition_2017_2020": "2017\u20132020 (IMPACT468)",
    "Modern_2021_2023": "2021\u20132023 (IMPACT505)",
}
ERA_SHORT = {
    "Early_2014_2017": "2014\u20132017",
    "Transition_2017_2020": "2017\u20132020",
    "Modern_2021_2023": "2021\u20132023",
}
ERA_COLOR = {
    "Early_2014_2017": "#0072B2",
    "Transition_2017_2020": "#E69F00",
    "Modern_2021_2023": "#009E73",
}


def fmt_minus(s: str) -> str:
    return s.replace("-", "\u2212")


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def clean_ax(ax):
    ax.grid(False)
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#000000")
        ax.spines[sp].set_linewidth(0.7)
    ax.tick_params(colors="#000000", labelcolor="#000000", width=0.65, length=3.0, labelsize=7.0)
    ax.xaxis.label.set_color("#000000")
    ax.yaxis.label.set_color("#000000")
    ax.title.set_color("#000000")


def panel_title(ax, letter: str, title: str, pad: float = 5.5):
    ax.set_title(f"{letter.lower()}   {title}", loc="left", fontsize=8.5, fontweight="bold", color="#000000", pad=pad)


def load_exact_steps(U):
    spec = importlib.util.spec_from_file_location("lu", BASE / "_WORK/02_code/07_landmark_upgrade.py")
    lu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lu)
    cns, _ = lu.era_cohorts()
    cns["family"] = cns.subtype.replace({"HR+/HER2+": "HER2+", "HR-/HER2+": "HER2+"})
    km_steps = []
    for (k, e), group in cns.groupby(["family", "ERA"]):
        fit = lu.KaplanMeierFitter().fit(group.time, event_observed=group.event)
        end = min(36.0, float(group.time.max()))
        t = np.unique(np.r_[0.0, group.loc[(group.event == 1) & (group.time <= end), "time"], end])
        km_steps.append(pd.DataFrame(dict(clock="post_cns", subtype=k, era=e, time=t, surv=fit.predict(t).values)))
    outcome = pd.read_csv(RES / "derived/upgrade_landmark_outcomes.csv", usecols=["subtype", "time", "status"])
    cif_steps = []
    for k, group in outcome.groupby("subtype"):
        t = np.unique(np.r_[0.0, group.loc[(group.status == 1) & (group.time <= 60), "time"], 60.0])
        vals = np.array([lu.aj_cif(group.time, group.status, z) for z in t])
        cif_steps.append(pd.DataFrame(dict(group=k, time=t, cif_cns=vals)))
    return pd.concat(cif_steps), pd.concat(km_steps)


def draw_log_forest(
    ax,
    rows,
    xlabel: str,
    ticks,
    xlim,
    show_p: bool = True,
    right_col_header: str = "HR (95% CI)",
    p_col_header: str = "P",
    text_x_hr: float = 1.04,
    text_x_p: float = 1.44,
    fontsize: float = 6.8,
):
    n = len(rows)
    ys = np.arange(n)[::-1]
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.7, n - 0.15)
    ax.axvline(1.0, color="#000000", lw=0.65, ls=(0, (2.5, 2.0)), zorder=1)
    for y, (lab, hr, lo, hi, pval, sig) in zip(ys, rows):
        col = "#D55E00" if (sig and hr > 1.0) else ("#0072B2" if (sig and hr < 1.0) else "#4D4D4D")
        lo_plot = max(lo, xlim[0] * 1.01)
        hi_plot = min(hi, xlim[1] * 0.99)
        ax.plot([lo_plot, hi_plot], [y, y], color=col, lw=1.05, solid_capstyle="butt", zorder=2)
        if lo < xlim[0]:
            ax.plot(xlim[0] * 1.03, y, "<", color=col, ms=3.5, zorder=3)
        if hi > xlim[1]:
            ax.plot(xlim[1] * 0.97, y, ">", color=col, ms=3.5, zorder=3)
        ax.plot(hr, y, "o", color=col, markeredgecolor="#000000", markeredgewidth=0.4, ms=4.4, zorder=4)
        ax.text(text_x_hr, y, f"{hr:.2f} ({lo:.2f}\u2013{hi:.2f})", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=fontsize, color="#000000", clip_on=False)
        if show_p and pval is not None:
            ax.text(text_x_p, y, fmt_p(pval), transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=fontsize, color="#000000", clip_on=False)
    ax.text(text_x_hr, n - 0.12, right_col_header, transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=fontsize, fontweight="bold", color="#000000", clip_on=False)
    if show_p:
        if p_col_header == "P":
            ax.text(text_x_p, n - 0.12, "P", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=fontsize, fontweight="bold", style="italic", color="#000000", clip_on=False)
        else:
            ax.text(text_x_p, n - 0.12, p_col_header, transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=fontsize, fontweight="bold", color="#000000", clip_on=False)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=fontsize + 0.1)
    ax.xaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter([f"{t:g}" for t in ticks]))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel(xlabel, fontsize=7.4)
    clean_ax(ax)


def save_pdf(fig, stem: str):
    fig.patch.set_facecolor("white")
    for ax in fig.axes:
        ax.grid(False)
        ax.set_facecolor("white")
    out_pdf = PDF_DIR / f"{stem}.pdf"
    fig.savefig(out_pdf, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("Wrote", out_pdf)


def save_supp(fig, stem: str):
    fig.patch.set_facecolor("white")
    for ax in fig.axes:
        ax.grid(False)
        ax.set_facecolor("white")
    out_png = SUPP_DIR / f"{stem}.png"
    fig.savefig(out_png, dpi=300, facecolor="white")
    plt.close(fig)
    print("Wrote", out_png)


def build_figure_1(U, cif, steps):
    fig = plt.figure(figsize=(W_IN, 7.15))
    gs = GridSpec(
        3, 2, figure=fig,
        height_ratios=[1.42, 0.35, 1.08],
        hspace=0.14, wspace=0.30,
        left=0.155, right=0.97, top=0.95, bottom=0.075,
    )
    axA = fig.add_subplot(gs[0, :])
    for s in SUBTYPE_ORDER:
        g = steps[steps.group == s].sort_values("time")
        n = int(U["cif"]["bootstrap"][s]["n"])
        ev = int(U["cif"]["bootstrap"][s]["events"])
        axA.plot(
            g.time, 100.0 * g.cif_cns,
            color=SUBTYPE_COLOR[s], drawstyle="steps-post", lw=1.65,
            label=f"{SUBTYPE_LABEL[s]} ($\\mathit{{n}}$ = {n:,}; {ev} events)",
            zorder=3,
        )
    axA.axvline(24.0, color="#000000", lw=0.65, ls=(0, (2.5, 2.0)), zorder=1)
    axA.text(24.8, 37.8, "24-month primary horizon", fontsize=7.0, color="#000000", va="center")
    axA.annotate(
        "Descriptive 60-month\nconvergence (29.4%\u201332.3%)",
        xy=(59.5, 30.8), xytext=(43.2, 11.2),
        fontsize=6.7, color="#000000", ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color="#000000", lw=0.6, connectionstyle="arc3,rad=0.15"),
    )
    axA.set_xlim(0, 60)
    axA.set_xticks([0, 12, 24, 36, 48, 60])
    axA.set_ylim(0, 42)
    axA.set_yticks([0, 10, 20, 30, 40])
    axA.set_xlabel("Months from day-30 landmark", fontsize=7.5, labelpad=2)
    axA.set_ylabel("Cumulative incidence (%)", fontsize=7.5)
    panel_title(axA, "a", "Cumulative incidence of recorded CNS metastasis by receptor subtype")
    leg = axA.legend(frameon=False, loc="upper left", borderaxespad=0.25, handlelength=1.8, fontsize=6.8)
    for t in leg.get_texts():
        t.set_color("#000000")
    clean_ax(axA)

    axR = fig.add_subplot(gs[1, :])
    axR.set_xlim(0, 60)
    axR.set_ylim(-0.35, 4.35)
    axR.axis("off")
    axR.text(-3.4, 4.15, "At risk", fontsize=6.8, fontweight="bold", ha="right", va="center", color="#000000")
    at_risk = U["cif"]["by_subtype_at_risk"]
    for s, ry in zip(SUBTYPE_ORDER, [3.15, 2.15, 1.15, 0.15]):
        axR.text(-3.4, ry, SUBTYPE_LABEL[s], fontsize=6.6, ha="right", va="center", color=SUBTYPE_COLOR[s], fontweight="bold")
        for t in (0, 12, 24, 36, 48, 60):
            axR.text(t, ry, f"{at_risk[s][str(t)]:,}", fontsize=6.6, ha="center", va="center", color="#000000")
    posA = axA.get_position()
    axR.set_position([posA.x0, posA.y0 - 0.168, posA.width, 0.106])

    axB = fig.add_subplot(gs[2, 0])
    posB = axB.get_position()
    axB.set_position([posB.x0, 0.075, posB.width, 0.275])
    x = np.arange(len(SUBTYPE_ORDER))
    cif24 = [100.0 * U["cif"]["bootstrap"][s]["m24"]["cif"] for s in SUBTYPE_ORDER]
    cif_lo = [100.0 * U["cif"]["bootstrap"][s]["m24"]["cif_lo"] for s in SUBTYPE_ORDER]
    cif_hi = [100.0 * U["cif"]["bootstrap"][s]["m24"]["cif_hi"] for s in SUBTYPE_ORDER]
    km24 = [100.0 * U["cif"]["bootstrap"][s]["m24"]["km"] for s in SUBTYPE_ORDER]
    yerr = np.vstack([np.array(cif24) - np.array(cif_lo), np.array(cif_hi) - np.array(cif24)])

    axB.bar(x - 0.19, cif24, width=0.36, color=[SUBTYPE_COLOR[s] for s in SUBTYPE_ORDER], edgecolor="#000000", linewidth=0.5, zorder=2)
    axB.errorbar(x - 0.19, cif24, yerr=yerr, fmt="none", ecolor="#000000", elinewidth=0.7, capsize=2.2, capthick=0.7, zorder=3)
    axB.bar(x + 0.19, km24, width=0.36, color="#D6DCE2", edgecolor="#000000", linewidth=0.5, zorder=2)
    for xi, c_val, hi_val, k_val in zip(x, cif24, cif_hi, km24):
        axB.text(xi - 0.19, hi_val + 1.0, f"{c_val:.1f}", ha="center", va="bottom", fontsize=6.5, color="#000000")
        axB.text(xi + 0.19, k_val + 1.0, f"{k_val:.1f}", ha="center", va="bottom", fontsize=6.5, color="#000000")
    axB.text(2.95, 42.2, "+36.8% relative\nKM overstatement", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#D55E00")
    axB.set_xticks(x)
    axB.set_xticklabels([SUBTYPE_LABEL[s] for s in SUBTYPE_ORDER], fontsize=6.8)
    axB.set_ylim(0, 48.5)
    axB.set_yticks([0, 10, 20, 30, 40])
    axB.set_ylabel("24-month estimate (%)", fontsize=7.5)
    panel_title(axB, "b", "24-month CIF vs naive 1 \u2212 Kaplan\u2013Meier", pad=5.5)
    handles = [
        tuple(Patch(facecolor=SUBTYPE_COLOR[s], edgecolor="#000000", lw=0.3) for s in SUBTYPE_ORDER),
        Patch(facecolor="#D6DCE2", edgecolor="#000000", lw=0.5),
    ]
    legB = axB.legend(handles=handles, labels=["Aalen\u2013Johansen CIF (95% CI)", "Naive 1 \u2212 Kaplan\u2013Meier"],
                      handler_map={tuple: HandlerTuple(ndivide=None, pad=0.015)}, frameon=False,
                      loc="upper left", borderaxespad=0.15, fontsize=6.5)
    for t in legB.get_texts():
        t.set_color("#000000")
    clean_ax(axB)

    axC = fig.add_subplot(gs[2, 1])
    posC = axC.get_position()
    axC.set_position([posC.x0, 0.075, posC.width, 0.275])
    death24 = [100.0 * float(cif[(cif.group == s) & (np.isclose(cif.time, 24.0))].cif_death.iloc[0]) for s in SUBTYPE_ORDER]
    bars = axC.bar(x, death24, width=0.58, color=[SUBTYPE_COLOR[s] for s in SUBTYPE_ORDER], edgecolor="#000000", linewidth=0.5, zorder=2)
    for b, h in zip(bars, death24):
        axC.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#000000")
    axC.set_xticks(x)
    axC.set_xticklabels([SUBTYPE_LABEL[s] for s in SUBTYPE_ORDER], fontsize=6.8)
    axC.set_ylim(0, 52)
    axC.set_yticks([0, 10, 20, 30, 40, 50])
    axC.set_ylabel("24-month competing death (%)", fontsize=7.5)
    panel_title(axC, "c", "Competing death prior to CNS metastasis", pad=5.5)
    clean_ax(axC)
    save_pdf(fig, "Figure_1")


def build_figure_2(U):
    fig = plt.figure(figsize=(W_IN, 7.35))
    axA = fig.add_axes([0.23, 0.65, 0.34, 0.28])
    axB = fig.add_axes([0.67, 0.65, 0.30, 0.28])
    axC = fig.add_axes([0.29, 0.08, 0.41, 0.46])

    anc = U["ancestry_wgd"]["by_ancestry"]
    labels = {
        "SAS": "South Asian", "ASJ-EUR": "Ashkenazi European",
        "nonASJ-EUR": "Non-Ashkenazi European", "EAS": "East Asian",
        "ADMIX_OTHER": "Admixed or other", "AFR": "African",
    }
    anc_order = sorted(anc, key=lambda k: anc[k]["wgd_pct"])
    anc_lab = [labels[k] for k in anc_order]
    vals = [anc[k]["wgd_pct"] for k in anc_order]
    counts = [(anc[k]["wgd_n"], anc[k]["n"]) for k in anc_order]
    cols = ["#D55E00" if k == "AFR" else "#0072B2" for k in anc_order]
    y = np.arange(len(vals))
    bars = axA.barh(y, vals, color=cols, edgecolor="#000000", linewidth=0.5, height=0.62)
    for b, h, (wn, tot) in zip(bars, vals, counts):
        axA.text(h + 1.2, b.get_y() + b.get_height() / 2, f"{h:.1f}% ({wn:,}/{tot:,})", va="center", ha="left", fontsize=6.5, color="#000000")
    axA.set_yticks(y)
    axA.set_yticklabels(anc_lab, fontsize=6.8)
    axA.set_xlim(0, 82)
    axA.set_ylim(-0.6, 6.15)
    axA.set_xticks([0, 20, 40, 60])
    axA.set_xlabel("Whole-genome duplication (%)", fontsize=7.5)
    afr_adj = U["ancestry_wgd"]["afr_vs_nonasj_subtype_adjusted"]
    axA.text(1.0, 5.82, f"AFR vs non-ASJ EUR: subtype-adj. OR {afr_adj['or']:.2f} ($\\mathit{{P}}$ < 0.001)", ha="left", va="center", fontsize=6.5, color="#000000")
    panel_title(axA, "a", "Exact index-sample WGD by ancestry", pad=5.5)
    clean_ax(axA)

    ht = U["cif"]["hr_tier_bootstrap"]
    tkeys = ["Double_negative", "Single_hit", "WGD_and_TP53"]
    tlabs = ["Neither", r"WGD or $\mathit{TP53}$", r"WGD and $\mathit{TP53}$"]
    tcols = ["#0072B2", "#E69F00", "#D55E00"]
    tvs = [100.0 * ht[k]["m24"]["cif"] for k in tkeys]
    tlo = [100.0 * ht[k]["m24"]["cif_lo"] for k in tkeys]
    thi = [100.0 * ht[k]["m24"]["cif_hi"] for k in tkeys]
    tns = [ht[k]["n"] for k in tkeys]
    tyerr = np.vstack([np.array(tvs) - np.array(tlo), np.array(thi) - np.array(tvs)])
    bx = np.arange(3)
    axB.bar(bx, tvs, color=tcols, edgecolor="#000000", linewidth=0.5, width=0.58, zorder=2)
    axB.errorbar(bx, tvs, yerr=tyerr, fmt="none", ecolor="#000000", elinewidth=0.75, capsize=2.5, capthick=0.75, zorder=3)
    for xi, v, hi in zip(bx, tvs, thi):
        axB.text(xi, hi + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, color="#000000")
    axB.set_xticks(bx)
    axB.set_xticklabels([f"{a}\n($\\mathit{{n}}$ = {n:,})" for a, n in zip(tlabs, tns)], fontsize=6.6)
    axB.set_ylim(0, 39)
    axB.set_yticks([0, 10, 20, 30])
    axB.set_ylabel("24-month CNS incidence (%)", fontsize=7.5)
    panel_title(axB, "b", "HR+/HER2\u2212 genomic tiers", pad=5.5)
    clean_ax(axB)

    m2 = U["models"]["cause_specific"]["m2"]["terms"]
    spec = [
        ("Age, per 10 years", "age10"),
        ("HR+/HER2+ (vs HR+/HER2\u2212)", "her2_hrpos"),
        ("HR\u2212/HER2+ (vs HR+/HER2\u2212)", "her2_hrneg"),
        ("TNBC (vs HR+/HER2\u2212)", "tnbc"),
        ("Lung metastasis", "lung"),
        ("Liver metastasis", "liver"),
        ("Bone metastasis", "bone"),
        ("African ancestry (vs non-ASJ EUR)", "anc_afr"),
        ("Whole-genome duplication", "wgd"),
        (r"$\mathit{TP53}$ alteration", "tp53"),
        (r"$\mathit{GATA3}$ alteration", "gata3"),
        (r"$\mathit{PIK3CA}$ alteration", "pik3ca"),
    ]
    rows = [(lab, m2[k]["hr"], m2[k]["lo"], m2[k]["hi"], m2[k]["p"], m2[k]["p"] < 0.05) for lab, k in spec]
    draw_log_forest(
        axC, rows,
        xlabel=r"Cause-specific hazard ratio (log scale, Model 2; $\mathit{n}$ = 2,398, 684 events)",
        ticks=[0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0],
        xlim=(0.45, 4.2),
        show_p=True,
        right_col_header="HR (95% CI)",
        p_col_header="P",
        text_x_hr=1.04,
        text_x_p=1.46,
        fontsize=6.8,
    )
    panel_title(axC, "c", "Multivariable cause-specific hazards for recorded CNS metastasis", pad=13.0)
    save_pdf(fig, "Figure_2")


def build_figure_3(U):
    """Figure 3 reordered to strict TRIPOD+AI monotonic order: a Discrimination -> b CIF calibration -> c Decision curve."""
    fig = plt.figure(figsize=(W_IN, 3.75))
    axA = fig.add_axes([0.115, 0.175, 0.145, 0.655])
    axB = fig.add_axes([0.430, 0.175, 0.220, 0.655])
    axC = fig.add_axes([0.745, 0.175, 0.225, 0.655])
    TITLE_PAD = 12.0

    # Panel a: Dot-whisker 24-month AUC comparison
    boot = U["prediction"]["bootstrap"]
    dev = U["prediction"]["development_oof"]
    items = [
        ("Dev (CV)\nClinical", dev["clinical"]["auc_cumulative_dynamic"], None, None, "#0072B2", "D"),
        ("Dev (CV)\nCombined", dev["genomic"]["auc_cumulative_dynamic"], None, None, "#D55E00", "D"),
        ("IMPACT505\nClinical", U["prediction"]["clinical"]["auc_cumulative_dynamic"], boot["auc_clinical"]["lo"], boot["auc_clinical"]["hi"], "#0072B2", "o"),
        ("IMPACT505\nCombined", U["prediction"]["genomic"]["auc_cumulative_dynamic"], boot["auc_genomic"]["lo"], boot["auc_genomic"]["hi"], "#D55E00", "o"),
    ]
    ys = np.arange(len(items))[::-1]
    axA.axvline(0.50, color="#000000", lw=0.65, ls=(0, (2.5, 2.0)), zorder=1)
    axA.text(1.06, 3.62, "AUC (95% CI)", transform=axA.get_yaxis_transform(), ha="left", va="bottom", fontsize=6.4, fontweight="bold", color="#000000", clip_on=False)
    for y, (lab, est, lo, hi, col, mk) in zip(ys, items):
        if lo is not None and hi is not None:
            axA.plot([lo, hi], [y, y], color=col, lw=1.05, zorder=2)
            axA.plot([lo, lo], [y - 0.11, y + 0.11], color=col, lw=0.85, zorder=2)
            axA.plot([hi, hi], [y - 0.11, y + 0.11], color=col, lw=0.85, zorder=2)
            axA.plot(est, y, mk, color=col, markeredgecolor="#000000", markeredgewidth=0.45, ms=4.8, zorder=3)
            txt = f"{est:.3f}\n({lo:.2f}\u2013{hi:.2f})"
        else:
            axA.plot(est, y, mk, color="white", markeredgecolor=col, markeredgewidth=1.15, ms=4.8, zorder=3)
            txt = f"{est:.3f}"
        axA.text(1.06, y, txt, transform=axA.get_yaxis_transform(), va="center", ha="left", fontsize=6.4, color="#000000", clip_on=False)
    axA.set_yticks(ys)
    axA.set_yticklabels([it[0] for it in items], fontsize=6.5)
    axA.set_xlim(0.39, 0.74)
    axA.set_xticks([0.4, 0.5, 0.6, 0.7])
    axA.set_ylim(-0.65, 3.65)
    axA.set_xlabel("24-month AUC", fontsize=7.5)
    panel_title(axA, "a", "Discrimination", pad=TITLE_PAD)
    clean_ax(axA)

    # Panel b: IMPACT505 CIF calibration
    bins = U["prediction"]["genomic"]["calibration_bins"]
    px = np.array([100.0 * b["pred"] for b in bins])
    oy = np.array([100.0 * b["obs"] for b in bins])
    olo = np.array([100.0 * b["obs_lo"] for b in bins])
    ohi = np.array([100.0 * b["obs_hi"] for b in bins])
    axB.plot([0, 48], [0, 48], color="#000000", lw=0.65, ls=(0, (2.5, 2.0)), zorder=1)
    axB.errorbar(px, oy, yerr=np.vstack([oy - olo, ohi - oy]), fmt="o", color="#0072B2", markeredgecolor="#000000", markeredgewidth=0.45, ms=4.8, ecolor="#0072B2", elinewidth=0.85, capsize=2.2, capthick=0.75, zorder=3)
    cal = U["prediction"]["genomic"]["calibration_cif"]
    sl_ci = U["prediction"]["bootstrap"]["slope_genomic"]
    oe_ci = U["prediction"]["bootstrap"]["oe_genomic"]
    sl_lo_s = fmt_minus(f"{sl_ci['lo']:.2f}")
    axB.text(
        1.6, 52.0,
        f"Slope = {cal['cal_slope']:.2f} ({sl_lo_s} to {sl_ci['hi']:.2f})\n"
        f"O/E = {cal['oe']:.2f} ({oe_ci['lo']:.2f}\u2013{oe_ci['hi']:.2f})\n"
        r"$\mathit{n}$ = 211 (43 CNS events)",
        ha="left", va="top", fontsize=6.2, color="#000000",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=5,
    )
    axB.set_xlim(0, 48)
    axB.set_ylim(0, 53.5)
    axB.set_xticks([0, 15, 30, 45])
    axB.set_yticks([0, 15, 30, 45])
    axB.set_xlabel("Predicted 24-month CIF (%)", fontsize=7.5)
    axB.set_ylabel("Observed 24-month CIF (%)", fontsize=7.5)
    panel_title(axB, "b", "IMPACT505 CIF calibration", pad=TITLE_PAD)
    clean_ax(axB)

    # Panel c: Decision curve analysis on IMPACT505
    d_g = pd.DataFrame(U["prediction"]["dca_curve_genomic"])
    d_c = pd.DataFrame(U["prediction"]["dca_curve_clinical"])
    d_g = d_g[(d_g.threshold >= 0.05) & (d_g.threshold <= 0.30)]
    d_c = d_c[(d_c.threshold >= 0.05) & (d_c.threshold <= 0.30)]
    axC.plot(100.0 * d_g.threshold, d_g.nb_model, color="#D55E00", lw=1.45, label="Clinical + genomic", zorder=4)
    axC.plot(100.0 * d_c.threshold, d_c.nb_model, color="#0072B2", lw=1.35, label="Clinical only", zorder=3)
    axC.plot(100.0 * d_g.threshold, d_g.nb_all, color="#4D4D4D", lw=0.85, ls=(0, (2.5, 2.0)), label="Select all", zorder=2)
    axC.axhline(0.0, color="#000000", lw=0.65, label="Select none", zorder=1)
    axC.set_xlim(5, 30)
    axC.set_xticks([5, 10, 15, 20, 25, 30])
    axC.set_ylim(-0.13, 0.21)
    axC.set_yticks([-0.10, -0.05, 0.00, 0.05, 0.10, 0.15, 0.20])
    axC.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt_minus(f"{v:.2f}")))
    axC.set_xlabel("Threshold probability (%)", fontsize=7.5)
    axC.set_ylabel("Net benefit", fontsize=7.5)
    panel_title(axC, "c", "Decision curve (IMPACT505)", pad=TITLE_PAD)
    legC = axC.legend(frameon=False, loc="upper right", borderaxespad=0.15, handlelength=1.4, fontsize=6.4, labelspacing=0.25)
    for t in legC.get_texts():
        t.set_color("#000000")
    clean_ax(axC)
    save_pdf(fig, "Figure_3")


def build_figure_4(U, km):
    fig = plt.figure(figsize=(W_IN, 6.50))
    leg_handles = [Line2D([0], [0], color=ERA_COLOR[e], lw=1.6, label=ERA_LABEL[e]) for e in ERA_ORDER]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.53, 0.99), ncol=3, frameon=False, fontsize=6.8, handlelength=1.6, columnspacing=1.2)

    top_specs = [
        ("a", "HER2+", "HER2-positive", "HER2_positive", 0.085, "ll"),
        ("b", "HR+/HER2-", "HR+/HER2\u2212", "HR_positive_HER2_negative", 0.405, "ur"),
        ("c", "TNBC", "Triple-negative", "TNBC", 0.725, "ur"),
    ]
    for letter, key, title, jkey, x0, box_pos in top_specs:
        ax = fig.add_axes([x0, 0.52, 0.255, 0.365])
        block = U["era"]["by_subtype"][jkey]["by_era_km"]
        count_lines = []
        for era in ERA_ORDER:
            g = km[(km.clock == "post_cns") & (km.subtype == key) & (km.era == era)].sort_values("time")
            g = g[g.time <= 36]
            n = int(block[era]["n"])
            deaths = int(block[era]["deaths"])
            ax.step(g.time, g.surv, where="post", color=ERA_COLOR[era], lw=1.45, zorder=3)
            count_lines.append((ERA_COLOR[era], f"{ERA_SHORT[era]}: {deaths}/{n}"))
        if box_pos == "ll":
            ax.plot([24.0, 24.0], [0.0, 1.0], color="#000000", lw=0.6, ls=(0, (2.5, 2.0)), zorder=1)
        else:
            ax.plot([24.0, 24.0], [0.0, 0.65], color="#000000", lw=0.6, ls=(0, (2.5, 2.0)), zorder=1)
        ax.set_xlim(0, 36)
        ax.set_xticks([0, 12, 24, 36])
        ax.set_ylim(0, 1.03)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Months after CNS metastasis", fontsize=7.2)
        if letter == "a":
            ax.set_ylabel("Overall survival probability", fontsize=7.5)
        panel_title(ax, letter, title, pad=5.5)

        if box_pos == "ll":
            rect = FancyBboxPatch((1.1, 0.025), 17.5, 0.325, boxstyle="round,pad=0.015,rounding_size=0.02", facecolor="white", edgecolor="#D0D0D0", linewidth=0.45, alpha=1.0, zorder=4)
            ax.add_patch(rect)
            ax.text(2.0, 0.33, r"Deaths / $\mathbf{\mathit{n}}$", fontsize=6.5, fontweight="bold", color="#000000", ha="left", va="top", zorder=6)
            for idx_c, (cc, txt) in enumerate(count_lines):
                ax.text(2.0, 0.245 - idx_c * 0.075, txt, fontsize=6.5, color=cc, fontweight="bold", ha="left", va="top", zorder=6)
        else:
            box_x0 = 16.8 if letter == "b" else 18.6
            box_w = 35.6 - box_x0
            rect = FancyBboxPatch((box_x0, 0.675), box_w, 0.325, boxstyle="round,pad=0.015,rounding_size=0.02", facecolor="white", edgecolor="#D0D0D0", linewidth=0.45, alpha=1.0, zorder=4)
            ax.add_patch(rect)
            ax.text(35.0, 0.98, r"Deaths / $\mathbf{\mathit{n}}$", fontsize=6.5, fontweight="bold", color="#000000", ha="right", va="top", zorder=6)
            for idx_c, (cc, txt) in enumerate(count_lines):
                ax.text(35.0, 0.895 - idx_c * 0.075, txt, fontsize=6.5, color=cc, fontweight="bold", ha="right", va="top", zorder=6)
        clean_ax(ax)

    axD = fig.add_axes([0.17, 0.095, 0.49, 0.29])
    order = [
        ("All patients", "ALL"),
        ("HER2-positive*", "HER2_positive"),
        ("HR+/HER2\u2212", "HR_positive_HER2_negative"),
        ("Triple-negative", "TNBC"),
    ]
    ys = np.arange(len(order))[::-1]
    axD.axvline(0.0, color="#000000", lw=0.65, ls=(0, (2.5, 2.0)), zorder=1)
    for y, (lab, key) in zip(ys, order):
        ow = U["era"]["by_subtype"][key]["ow_corrected"]
        bt = U["era"]["by_subtype"][key]["ow_corrected_bootstrap"]["rmst_diff_weighted"]
        hr_t = ow["ow_cox"]["terms"]["tr"]
        diff = ow["rmst_diff_weighted"]
        lo, hi = bt["lo"], bt["hi"]
        col = "#009E73" if key == "HER2_positive" else "#0072B2"
        axD.plot([lo, hi], [y, y], color=col, lw=1.15, solid_capstyle="butt", zorder=2)
        axD.plot(diff, y, "o", color=col, markeredgecolor="#000000", markeredgewidth=0.45, ms=4.8, zorder=3)
        axD.text(1.03, y, fmt_minus(f"{diff:.1f} ({lo:.1f} to {hi:.1f})"), transform=axD.get_yaxis_transform(), ha="left", va="center", fontsize=6.7, color="#000000", clip_on=False)
        axD.text(1.37, y, f"{hr_t['hr']:.2f} ({hr_t['lo']:.2f}\u2013{hr_t['hi']:.2f})", transform=axD.get_yaxis_transform(), ha="left", va="center", fontsize=6.7, color="#000000", clip_on=False)
    axD.text(1.03, len(order) - 0.35, "\u0394RMST, mo (95% CI)", transform=axD.get_yaxis_transform(), ha="left", va="bottom", fontsize=6.7, fontweight="bold", color="#000000", clip_on=False)
    axD.text(1.37, len(order) - 0.35, "OW HR (95% CI)", transform=axD.get_yaxis_transform(), ha="left", va="bottom", fontsize=6.7, fontweight="bold", color="#000000", clip_on=False)
    axD.set_yticks(ys)
    axD.set_yticklabels([o[0] for o in order], fontsize=7.0)
    axD.set_xlim(-5.5, 12.0)
    axD.set_xticks([-5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0])
    axD.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt_minus(f"{v:.1f}")))
    axD.set_ylim(-0.65, len(order) - 0.35)
    axD.set_xlabel("Overlap-weighted 24-month RMST difference, months (IMPACT505 minus 2014\u20132017)", fontsize=7.4)
    panel_title(axD, "d", "Overlap-weighted survival contrast after post-sequencing CNS metastasis", pad=16.0)
    clean_ax(axD)
    fig.text(0.085, 0.015, "*HER2-positive IMPACT505 subgroup had 3 deaths among 20 patients (median follow-up 12.2 months); HR is unstable.", fontsize=6.5, color="#000000")
    save_pdf(fig, "Figure_4")


def build_figure_5(U):
    """Figure 5 with aligned panel title baselines (pad=12.0) and widened left xlim=0.08 on Panel c."""
    fig = plt.figure(figsize=(W_IN, 3.95))
    axA = fig.add_axes([0.075, 0.215, 0.215, 0.605])
    axB = fig.add_axes([0.415, 0.215, 0.140, 0.605])
    axC = fig.add_axes([0.755, 0.215, 0.115, 0.605])
    TITLE_PAD = 12.0

    img = U["imaging"]["by_era"]
    iv = [img[e]["pct_any_mr"] for e in ERA_ORDER]
    inums = [(img[e]["n_any_mr"], img[e]["n_patients_with_a_progression_study"]) for e in ERA_ORDER]
    bars = axA.bar(np.arange(3), iv, color=[ERA_COLOR[e] for e in ERA_ORDER], edgecolor="#000000", linewidth=0.5, width=0.60, zorder=2)
    for b, h in zip(bars, iv):
        axA.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.7, color="#000000")
    axA.set_xticks(np.arange(3))
    axA.set_xticklabels([f"{ERA_SHORT[e]}\n($\\mathit{{n}}$ = {tot:,})" for e, (_, tot) in zip(ERA_ORDER, inums)], fontsize=6.3)
    axA.set_ylim(0, 108)
    axA.set_yticks([0, 20, 40, 60, 80, 100])
    axA.set_ylabel("Patients with any MR study (%)", fontsize=7.4)
    mr_or = U["imaging"]["patient_level_modern_vs_early_or"]
    axA.text(1.0, 103.0, f"Later vs early OR {mr_or['or']:.2f} ($\\mathit{{P}}$ = {mr_or['p']:.3f})", ha="center", va="top", fontsize=6.4, color="#000000")
    panel_title(axA, "a", "Any MR study (nonspecific site)", pad=TITLE_PAD)
    clean_ax(axA)

    drugs = [
        ("Tucatinib or\nT-DXd (63/140)", "her2_tucatinib_or_tdxd"),
        ("Tucatinib\n(45/140)", "her2_tucatinib"),
        ("T-DXd\n(45/140)", "her2_tdxd"),
        ("Sacituzumab\ngovitecan (33/164)", "tnbc_sacituzumab"),
    ]
    rowsB = []
    for lab, key in drugs:
        t = U["era"]["drugs"][key]["cox"]["terms"]["tx"]
        rowsB.append((lab, t["hr"], t["lo"], t["hi"], t["p"], t["p"] < 0.05))
    draw_log_forest(axB, rowsB, xlabel="Time-dependent HR\n(log scale)", ticks=[0.5, 1.0, 2.0, 3.0], xlim=(0.38, 3.4), show_p=False, right_col_header="HR (95% CI)", text_x_hr=1.06, fontsize=6.4)
    panel_title(axB, "b", "Drug history and survival", pad=TITLE_PAD)

    m1_spec = [
        ("All patients", "ALL"),
        ("HR+/HER2\u2212", "HR_positive_HER2_negative"),
        ("TNBC", "TNBC"),
    ]
    rowsC = []
    for lab, key in m1_spec:
        t = U["era"]["os_from_incident_m1"][key]["ow"]["ow_cox"]["terms"]["tr"]
        rowsC.append((lab, t["hr"], t["lo"], t["hi"], t["p"], t["p"] < 0.05))
    draw_log_forest(axC, rowsC, xlabel="Overlap-weighted HR\n(log scale)", ticks=[0.1, 0.2, 0.5, 1.0, 1.5], xlim=(0.08, 1.65), show_p=False, right_col_header="HR (95% CI)", text_x_hr=1.06, fontsize=6.4)
    panel_title(axC, "c", "OS from incident metastasis", pad=TITLE_PAD)
    save_pdf(fig, "Figure_5")


def build_supplementary_figures(U, py_ext, r_cc):
    # Figure S1: a Early-exclusion audit; b 24-month competing-risk bias; c Landmark sensitivity (aligned baselines)
    fig = plt.figure(figsize=(W_IN, 3.70))
    axA = fig.add_axes([0.075, 0.20, 0.235, 0.65])
    axB = fig.add_axes([0.390, 0.20, 0.255, 0.65])
    axC = fig.add_axes([0.725, 0.20, 0.245, 0.65])
    PAD1 = 6.0

    aud = U["audit"]["incident_m1_clock"]
    vals = [100.0 * float(aud["asymmetric_excluding_day_1_to_30_cns"]["cif12"]), 100.0 * float(aud["restored_including_day_1_to_30_cns"]["cif12"])]
    bars = axA.bar([0, 1], vals, color=["#8C96A0", "#0072B2"], edgecolor="#000000", linewidth=0.5, width=0.52)
    for b, h in zip(bars, vals):
        axA.text(b.get_x() + b.get_width() / 2, h + 0.45, f"{h:.2f}%", ha="center", va="bottom", fontsize=6.6, color="#000000")
    axA.set_xticks([0, 1])
    axA.set_xticklabels(["Asymmetric rule\n(26 early dropped)", "Restored timeline\n(all early counted)"], fontsize=6.3)
    axA.set_ylim(0, 19)
    axA.set_yticks([0, 5, 10, 15])
    axA.set_ylabel("12-month CNS incidence (%)", fontsize=7.3)
    panel_title(axA, "a", "Early-exclusion audit", pad=PAD1)
    clean_ax(axA)

    bias = [U["cif"]["bootstrap"][s]["m24"]["km_relative_bias_pct"] for s in SUBTYPE_ORDER]
    ov_bias = U["cif"]["bootstrap"]["overall"]["m24"]["km_relative_bias_pct"]
    bars = axB.bar(np.arange(4), bias, color=[SUBTYPE_COLOR[s] for s in SUBTYPE_ORDER], edgecolor="#000000", linewidth=0.5, width=0.58)
    axB.axhline(ov_bias, color="#000000", lw=0.65, ls=(0, (2.5, 2.0)), zorder=1)
    axB.text(1.45, ov_bias + 1.5, f"Overall: +{ov_bias:.1f}%", fontsize=6.3, color="#000000", ha="center", va="bottom")
    wb = dict(facecolor="white", edgecolor="none", pad=0.3)
    for b, h in zip(bars, bias):
        axB.text(b.get_x() + b.get_width() / 2, h + 0.6, f"+{h:.1f}%", ha="center", va="bottom", fontsize=6.3, color="#000000", bbox=wb, zorder=4)
    axB.set_xticks(np.arange(4))
    axB.set_xticklabels(["HR+/\nHER2\u2212", "HR+/\nHER2+", "HR\u2212/\nHER2+", "TNBC"], fontsize=6.2)
    axB.set_ylim(0, 45)
    axB.set_yticks([0, 10, 20, 30, 40])
    axB.set_ylabel("Relative KM overstatement (%)", fontsize=7.3)
    panel_title(axB, "b", "24-month competing-risk bias", pad=PAD1)
    clean_ax(axB)

    lms = [py_ext["landmark_sensitivity"][f"day_{d}"] for d in (0, 30, 60, 90)]
    lx = np.arange(4)
    ov_c = [v["overall_cif24_pct"] for v in lms]
    tn_c = [v["tnbc_cif24_pct"] for v in lms]
    tn_k = [v["tnbc_km24_pct"] for v in lms]
    axC.plot(lx, tn_k, "s--", color="#7F7F7F", lw=1.1, ms=4.2, label="TNBC naive 1 \u2212 KM")
    axC.plot(lx, tn_c, "o-", color="#D55E00", lw=1.35, ms=4.5, markeredgecolor="#000000", markeredgewidth=0.4, label="TNBC CIF")
    axC.plot(lx, ov_c, "o-", color="#0072B2", lw=1.35, ms=4.5, markeredgecolor="#000000", markeredgewidth=0.4, label="Overall CIF")
    for xi, v1, v2 in zip(lx, ov_c, tn_c):
        axC.text(xi, v1 - 3.0, f"{v1:.1f}", ha="center", va="top", fontsize=6.1, color="#0072B2")
        axC.text(xi, v2 + 1.4, f"{v2:.1f}", ha="center", va="bottom", fontsize=6.1, color="#D55E00")
    axC.set_xticks(lx)
    axC.set_xticklabels(["Day 0", "Day 30\n(primary)", "Day 60", "Day 90"], fontsize=6.2)
    axC.set_xlim(-0.42, 3.42)
    axC.set_ylim(10, 46)
    axC.set_yticks([10, 20, 30, 40])
    axC.set_ylabel("24-month CNS risk (%)", fontsize=7.3)
    panel_title(axC, "c", "Landmark sensitivity", pad=PAD1)
    legC = axC.legend(frameon=False, loc="upper right", borderaxespad=0.15, fontsize=5.9, handlelength=1.4, labelspacing=0.2)
    for t in legC.get_texts():
        t.set_color("#000000")
    clean_ax(axC)
    save_supp(fig, "Figure_S1")

    # Figure S2 (Thematically cohesive: Subdistribution & Non-Proportionality Decomposition!)
    # a: Fine-Gray Model 2 vs Model 3; b: Piecewise hazards at 12 months (exact aligned title baselines!)
    fig = plt.figure(figsize=(W_IN, 4.65))
    axA = fig.add_axes([0.175, 0.15, 0.210, 0.665])
    axB = fig.add_axes([0.655, 0.15, 0.195, 0.665])
    PAD2 = 22.0

    fg2 = r_cc["fine_gray_m2_r"]["terms"]
    fg3 = r_cc["fine_gray_m3_r"]["terms"]
    fg_items = [
        ("TNBC", "tnbc"),
        ("Bone metastasis", "bone"),
        ("Lung metastasis", "lung"),
        ("Liver metastasis", "liver"),
        ("African ancestry", "anc_afr"),
        ("WGD", "wgd"),
        (r"$\mathit{TP53}$", "tp53"),
        (r"$\mathit{GATA3}$", "gata3"),
    ]
    ysA = np.arange(len(fg_items))[::-1]
    axA.set_xscale("log")
    axA.set_xlim(0.50, 3.0)
    axA.set_ylim(-0.7, len(fg_items) - 0.15)
    axA.axvline(1.0, color="#000000", lw=0.65, ls=(0, (2.5, 2.0)), zorder=1)
    for y_i, (lab, k) in zip(ysA, fg_items):
        t2, t3 = fg2[k], fg3[k]
        axA.plot([t2["lo"], t2["hi"]], [y_i + 0.14, y_i + 0.14], color="#0072B2", lw=1.0, zorder=2)
        axA.plot(t2["shr"], y_i + 0.14, "o", color="#0072B2", markeredgecolor="#000000", markeredgewidth=0.35, ms=3.8, zorder=3)
        axA.plot([t3["lo"], t3["hi"]], [y_i - 0.14, y_i - 0.14], color="#D55E00", lw=1.0, zorder=2)
        axA.plot(t3["shr"], y_i - 0.14, "s", color="#D55E00", markeredgecolor="#000000", markeredgewidth=0.35, ms=3.6, zorder=3)
        axA.text(1.05, y_i, f"{t2['shr']:.2f} / {t3['shr']:.2f}", transform=axA.get_yaxis_transform(), ha="left", va="center", fontsize=6.2, color="#000000", clip_on=False)
    axA.text(1.05, len(fg_items) - 0.12, "M2 / M3 sHR", transform=axA.get_yaxis_transform(), ha="left", va="bottom", fontsize=6.2, fontweight="bold", color="#000000", clip_on=False)
    axA.set_yticks(ysA)
    axA.set_yticklabels([x[0] for x in fg_items], fontsize=6.4)
    axA.xaxis.set_major_locator(mticker.FixedLocator([0.5, 1.0, 2.0, 3.0]))
    axA.xaxis.set_major_formatter(mticker.FixedFormatter(["0.5", "1", "2", "3"]))
    axA.xaxis.set_minor_locator(mticker.NullLocator())
    axA.set_xlabel("Fine\u2013Gray sHR (log scale)", fontsize=7.3)
    legA = axA.legend(
        handles=[
            Line2D([0], [0], marker="o", color="#0072B2", markeredgecolor="#000000", markeredgewidth=0.35, ms=3.8, lw=1.0, label="Model 2 (no FGA)"),
            Line2D([0], [0], marker="s", color="#D55E00", markeredgecolor="#000000", markeredgewidth=0.35, ms=3.6, lw=1.0, label="Model 3 (+ FGA)"),
        ],
        frameon=False, loc="upper left", bbox_to_anchor=(-0.05, 1.11), ncol=2, fontsize=5.9, handlelength=1.1, columnspacing=0.8,
    )
    for t in legA.get_texts():
        t.set_color("#000000")
    panel_title(axA, "a", "Fine\u2013Gray Model 2 vs Model 3", pad=PAD2)
    clean_ax(axA)

    early = U["models"]["piecewise_m2"]["months_0_to_12"]["terms"]
    late = U["models"]["piecewise_m2"]["months_after_12"]["terms"]
    pw_spec = [
        ("TNBC (0\u201312 mo)", early["tnbc"]),
        ("TNBC (>12 mo)", late["tnbc"]),
        (r"$\mathit{TP53}$ (0" + "\u201312 mo)", early["tp53"]),
        (r"$\mathit{TP53}$ (>12 mo)", late["tp53"]),
        ("WGD (0\u201312 mo)", early["wgd"]),
        ("WGD (>12 mo)", late["wgd"]),
        (r"$\mathit{GATA3}$ (0" + "\u201312 mo)", early["gata3"]),
        (r"$\mathit{GATA3}$ (>12 mo)", late["gata3"]),
    ]
    rowsB = [(lab, t["hr"], t["lo"], t["hi"], t["p"], t["p"] < 0.05) for lab, t in pw_spec]
    draw_log_forest(axB, rowsB, xlabel="Cause-specific HR\n(log scale)", ticks=[0.5, 1.0, 2.0], xlim=(0.38, 2.55), show_p=False, right_col_header="HR (95% CI)", text_x_hr=1.05, fontsize=6.4)
    panel_title(axB, "b", "Piecewise hazards at 12 months", pad=PAD2)
    save_supp(fig, "Figure_S2")

    # Figure S3 (Thematically cohesive: Post-CNS Overlap-Weighting Diagnostics & RMST Horizon Sensitivity!)
    # a: Covariate balance Love plot; b: RMST horizon & subtype sensitivity (exact aligned title baselines!)
    fig = plt.figure(figsize=(W_IN, 4.60))
    axA = fig.add_axes([0.195, 0.15, 0.245, 0.70])
    axB = fig.add_axes([0.625, 0.15, 0.205, 0.70])
    PAD3 = 14.0

    smd_pre = py_ext["era_rmst_horizons_and_subtype_ow"]["tau_24m"]["ALL_plus_subtype"]["smd_pre"]
    smd_post = py_ext["era_rmst_horizons_and_subtype_ow"]["tau_24m"]["ALL_plus_subtype"]["smd_post"]
    cov_order = ["age10", "prior_yes", "prior_unk", "agents", "visc", "met_sample", "sub_tnbc", "sub_her2_hrpos", "sub_her2_hrneg"]
    cov_lab = [
        "Age at CNS", "Prior medication", "Medication unknown",
        "Pre-sequencing agents", "Visceral disease", "Metastatic sample",
        "TNBC subtype", "HR+/HER2+ subtype", "HR\u2212/HER2+ subtype",
    ]
    y = np.arange(len(cov_order))[::-1]
    pre = [abs(smd_pre[k]) for k in cov_order]
    post = [abs(smd_post[k]) for k in cov_order]
    for yi, a, b in zip(y, pre, post):
        axA.plot([b, a], [yi, yi], color="#BDBDBD", lw=0.9, zorder=1)
    axA.plot(pre, y, "o", color="#D55E00", markeredgecolor="#000000", markeredgewidth=0.4, ms=4.5, label="Unweighted", zorder=3)
    axA.plot(post, y, "o", color="#0072B2", markeredgecolor="#000000", markeredgewidth=0.4, ms=4.5, label="Overlap-weighted", zorder=4)
    axA.axvline(0.10, color="#000000", lw=0.6, ls=(0, (2.5, 2.0)), zorder=1)
    axA.set_yticks(y)
    axA.set_yticklabels(cov_lab, fontsize=6.4)
    axA.set_xlim(-0.06, 1.55)
    axA.set_xticks([0.0, 0.5, 1.0, 1.5])
    axA.set_xlabel("Absolute standardized difference", fontsize=7.3)
    panel_title(axA, "a", "Post-CNS era covariate balance", pad=PAD3)
    leg = axA.legend(frameon=False, loc="lower right", borderaxespad=0.2, fontsize=6.3)
    for t in leg.get_texts():
        t.set_color("#000000")
    clean_ax(axA)

    rm_rows = []
    for tau_lbl, tkey in [("12 mo", "tau_12m"), ("18 mo", "tau_18m"), ("24 mo", "tau_24m")]:
        v1 = py_ext["era_rmst_horizons_and_subtype_ow"][tkey]["ALL"]
        v2 = py_ext["era_rmst_horizons_and_subtype_ow"][tkey]["ALL_plus_subtype"]
        rm_rows.append((f"Primary OW ({tau_lbl})", v1["rmst_diff_w"], v1["rmst_diff_ci"]["lo"], v1["rmst_diff_ci"]["hi"], "#0072B2"))
        rm_rows.append((f"+ Subtype OW ({tau_lbl})", v2["rmst_diff_w"], v2["rmst_diff_ci"]["lo"], v2["rmst_diff_ci"]["hi"], "#009E73"))
    ysB = np.arange(len(rm_rows))[::-1]
    axB.axvline(0.0, color="#000000", lw=0.65, ls=(0, (2.5, 2.0)), zorder=1)
    for y_i, (lab, est, lo, hi, col) in zip(ysB, rm_rows):
        axB.plot([lo, hi], [y_i, y_i], color=col, lw=1.1, zorder=2)
        axB.plot(est, y_i, "o", color=col, markeredgecolor="#000000", markeredgewidth=0.4, ms=4.5, zorder=3)
        est_s = "0.0" if abs(est) < 0.05 else fmt_minus(f"{est:.1f}")
        lo_s = fmt_minus(f"{lo:.1f}")
        axB.text(1.04, y_i, f"{est_s} ({lo_s} to {hi:.1f})", transform=axB.get_yaxis_transform(), ha="left", va="center", fontsize=6.1, color="#000000", clip_on=False)
    axB.text(1.04, len(rm_rows) - 0.25, "\u0394RMST, mo", transform=axB.get_yaxis_transform(), ha="left", va="bottom", fontsize=6.2, fontweight="bold", color="#000000", clip_on=False)
    axB.set_yticks(ysB)
    axB.set_yticklabels([r[0] for r in rm_rows], fontsize=6.3)
    axB.set_xlim(-3.0, 4.8)
    axB.set_xticks([-2, 0, 2, 4])
    axB.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt_minus(f"{v:g}")))
    axB.set_ylim(-0.65, len(rm_rows) - 0.25)
    axB.set_xlabel("Overlap-weighted \u0394RMST (mo)", fontsize=7.3)
    panel_title(axB, "b", "RMST horizon & subtype sensitivity", pad=PAD3)
    clean_ax(axB)
    save_supp(fig, "Figure_S3")


def main():
    U = json.loads((RES / "upgrade_primary.json").read_text(encoding="utf-8"))
    py_ext = json.loads((UPG / "python_extended_audit.json").read_text(encoding="utf-8"))
    r_cc = json.loads((UPG / "r_full_crosscheck.json").read_text(encoding="utf-8"))
    cif = pd.read_csv(RES / "derived/upgrade_cif_subtype.csv")
    steps, km = load_exact_steps(U)

    build_figure_1(U, cif, steps)
    build_figure_2(U)
    build_figure_3(U)
    build_figure_4(U, km)
    build_figure_5(U)
    build_supplementary_figures(U, py_ext, r_cc)
    print("[FIGURES] Round 2 complete!")


if __name__ == "__main__":
    main()
