"""
Generate 5 Publication-Grade IEEE-Styled Figures (300 DPI)
Uses standardized scenario names identical to tables, CSVs, and paper text:
  Current, Cost-based, Subsidized, Current + levers, California base, California high self-use.
Zero em dashes, en dashes, or double dashes in any text.
"""

import os
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "output")
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def fmt1(val):
    return str(Decimal(str(round(float(val), 2))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def build_all_figures():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.10,
    })

    C_NAVY, C_BLUE, C_TEAL, C_AMBER, C_GOLD, C_GRAY, C_RED = (
        "#1B365D", "#2E6DA4", "#2A9D8F", "#E76F51", "#E9C46A", "#6C757D", "#C0392B"
    )

    df_core = pd.read_csv(os.path.join(OUT_DIR, "scenario_summary.csv"))
    df_hr = pd.read_csv(os.path.join(OUT_DIR, "hourly_sample_profiles.csv"))
    df_or = pd.read_csv(os.path.join(OUT_DIR, "table4_orientation_ev.csv"))
    df_st = pd.read_csv(os.path.join(DATA_DIR, "state_penetration_payback.csv"))

    def get_val(scen_name, col):
        m = df_core[df_core["scenario"] == scen_name]
        assert len(m) == 1, f"Scenario lookup failed for {scen_name}"
        return float(m[col].values[0])

    # FIG 1: Cross-Sectional State Solar Penetration vs. Payback
    fig, ax = plt.subplots(figsize=(6.8, 3.05))
    rho, _ = spearmanr(df_st["payback_yr"], df_st["owner_solar_pct"])
    ax.scatter(df_st["payback_yr"], df_st["owner_solar_pct"], s=30, color="#A8BFD8",
               edgecolor=C_NAVY, lw=0.6, alpha=0.85, zorder=3, label="U.S. States & DC (n = 45)")
    highlights = {
        "MI": (C_NAVY, (9, -10), "MI (14.5 yr, 1.6%)"),
        "CA": (C_AMBER, (8, -4), "CA (7.7 yr, 26.9%)"),
        "HI": (C_GOLD, (-104, -3), "HI (10.6 yr, 39.8%)"),
        "MA": (C_TEAL, (-5, 10), "MA (6.9 yr, 11.8%)"),
        "NV": (C_RED, (7, -2), "NV (16.9 yr, 19.2%)"),
        "CO": (C_RED, (-58, 9), "CO (15.7 yr, 11.5%)"),
        "UT": (C_RED, (-68, 9), "UT (22.6 yr, 10.3%)"),
        "AZ": (C_GRAY, (6, 4), "AZ"),
    }
    for st, (col, offset, lbl) in highlights.items():
        row = df_st[df_st["state"] == st].iloc[0]
        sz = 72 if st in ["MI", "CA"] else 46
        ax.scatter(row["payback_yr"], row["owner_solar_pct"], s=sz, color=col, edgecolor="black", lw=0.7, zorder=5)
        ax.annotate(lbl, (row["payback_yr"], row["owner_solar_pct"]), xytext=offset,
                    textcoords="offset points", fontsize=7.2,
                    fontweight="bold" if st in ["MI", "CA", "NV"] else "normal",
                    color=col if st != "HI" else "#8A6D1D")
    x_grid = np.linspace(5.0, 23.2, 100)
    coeffs = np.polyfit(df_st["payback_yr"], np.log(df_st["owner_solar_pct"]), 1)
    ax.plot(x_grid, np.exp(np.polyval(coeffs, x_grid)), color=C_GRAY, lw=1.2, ls="--", zorder=2,
            label=f"Log-linear fit (Spearman r = {rho:.2f}, p < 0.001)")
    ax.set_xlabel("State Average Post-ITC Solar Payback Period (Years, EnergySage Dec 2026)")
    ax.set_ylabel("Owner-Occupied Solar Share (%, ACS 2025)")
    ax.set_xlim(4.5, 24.5); ax.set_ylim(-1.0, 43.5)
    ax.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95)
    ax.set_title("Fig. 1. Cross-Sectional State Solar Penetration vs. Estimated Payback (with Legacy-NEM Outliers)", pad=9)
    fig.savefig(os.path.join(FIG_DIR, "fig1_penetration_vs_payback.png"))
    plt.close(fig)

    # FIG 2: Detroit Hourly Solar Production vs. Reference Load
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), sharey=True)
    h = df_hr["hour"].values
    ax = axes[0]
    ax.axvspan(16, 20, color=C_AMBER, alpha=0.18, label="Summer Peak Window (16:00 to 20:00)")
    ax.plot(h, df_hr["sum_pv_south"], color=C_GOLD, lw=2.1, label="PV South (180 deg)")
    ax.plot(h, df_hr["sum_pv_west"], color=C_AMBER, lw=1.8, ls="--", label="PV West (270 deg)")
    ax.plot(h, df_hr["sum_load"], color=C_NAVY, lw=2.0, label="Synthetic Home Load")
    ax.fill_between(h, np.minimum(df_hr["sum_pv_south"], df_hr["sum_load"]), df_hr["sum_pv_south"],
                    where=(df_hr["sum_pv_south"] > df_hr["sum_load"]), color=C_GOLD, alpha=0.22)
    ax.set_title("(a) Typical Summer Weekday (July)"); ax.set_xlabel("Hour of Day (Local Time)")
    ax.set_ylabel("Average Power (kW)"); ax.set_xlim(0, 23); ax.set_xticks([0, 4, 8, 12, 16, 20, 23]); ax.set_ylim(0, 6.2)
    ax = axes[1]
    ax.axvspan(16, 20, color=C_AMBER, alpha=0.12)
    ax.plot(h, df_hr["win_pv_south"], color=C_GOLD, lw=2.1)
    ax.plot(h, df_hr["win_pv_west"], color=C_AMBER, lw=1.8, ls="--")
    ax.plot(h, df_hr["win_load"], color=C_NAVY, lw=2.0)
    ax.set_title("(b) Typical Winter Weekday (January)"); ax.set_xlabel("Hour of Day (Local Time)")
    ax.set_xlim(0, 23); ax.set_xticks([0, 4, 8, 12, 16, 20, 23])
    handles, labels_l = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_l, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=7.0, frameon=True)
    fig.suptitle("Fig. 2. Detroit 8 kW DC NREL PVWatts v8.5.0 Hourly Production vs. Synthetic Load", fontsize=9.2, fontweight="bold", y=1.08)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(os.path.join(FIG_DIR, "fig2_hourly_profiles.png"))
    plt.close(fig)

    # FIG 3: Matched Self-Use & Three-Bucket Economics (Standardized Names)
    fig, ax = plt.subplots(figsize=(7.6, 3.05))
    bars = [
        ("Current\n(38.5% SU)\n$2.87/W",          "Current",                              C_NAVY),
        ("California\nbase\n$2.54/W",            "California base",                      C_AMBER),
        ("Current +\nFull EV + shift\n$2.87/W", "Current + Full EV + shift",                    C_BLUE),
        ("California\nhigh SU\n$2.54/W",         "California high self-use",             "#D95F3B"),
        ("Cost-based\n(PV only)\n$2.87/W",       "Cost-based",                           C_GRAY),
        ("Current +\nlevers\n($2.87/W)",         "Current + levers ($2.87/W)",           "#3A7CA5"),
        ("Current +\nlevers\n($2.00/W)",         "Current + levers ($2.00/W target)",    C_TEAL),
        ("Hypothetical\n$1.50/W\n(Current)",     "Hypothetical $1.50/W (Current)",       C_GOLD),
        ("Hypothetical\n$1.50/W\n(CA high)",     "Hypothetical $1.50/W (California high)","#C99700"),
    ]
    x = np.arange(len(bars))
    pbs = [get_val(b[1], "simple_payback_yr") for b in bars]
    savs = [get_val(b[1], "annual_saving_yr1") for b in bars]
    ax.bar(x, pbs, width=0.58, color=[b[2] for b in bars], edgecolor="white", lw=0.8, zorder=3)
    for i, (pb, sv) in enumerate(zip(pbs, savs)):
        ax.text(i, pb + 0.35, f"{fmt1(pb)} yr\n(${sv:,.0f})", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#222222")
    ax.axhline(8.0, color=C_AMBER, ls="--", lw=1.0, zorder=2)
    ax.text(8.0, 8.45, "8-yr\nthreshold", color=C_AMBER, fontsize=6.8, ha="center", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars], fontsize=6.4)
    ax.set_ylabel("Simple Cash Payback Period (Years)"); ax.set_ylim(0, 19.5)
    ax.set_title("Fig. 3. Matched Self-Use Comparison (Current vs. California) and Three-Bucket Economics (8 kW DC Cash)", pad=9)
    fig.savefig(os.path.join(FIG_DIR, "fig3_matched_comparison.png"))
    plt.close(fig)

    # FIG 4: Full 5-Term Cost-Shift & Summer Peak Reduction (Standardized Names)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95))
    ax = axes[0]
    cs_items = [
        ("Current",                 "Current",                  C_NAVY),
        ("Cost-based",              "Cost-based",               C_TEAL),
        ("Subsidized",              "Subsidized",               C_AMBER),
        ("Cost-based\n+ Bat VPP",   "Cost-based + Battery VPP", C_BLUE),
        ("Subsidized\n+ Bat VPP",   "Subsidized + Battery VPP", C_RED),
    ]
    x0 = np.arange(len(cs_items))
    y0 = [get_val(c[1], "cost_shift_10pct_yr") for c in cs_items]
    ax.bar(x0, y0, width=0.56, color=[c[2] for c in cs_items], edgecolor="white", zorder=3)
    for i, v in enumerate(y0):
        ax.text(i, v + 2.5, f"${v:.0f}/yr", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(x0); ax.set_xticklabels([c[0] for c in cs_items], fontsize=6.8)
    ax.set_ylabel("Non-Solar Impact at 10% Share ($/yr)"); ax.set_ylim(0, 148)
    ax.set_title("(a) 5-Term Cost Shift (MISO PY26/27 $46/kW)")

    ax = axes[1]
    sw_pk = float(df_or[df_or["scenario"] == "Current (Southwest, 225 deg)"]["peak_red_16_20_kw"].values[0])
    pk_items = [
        ("Current\n(South)",       get_val("Current", "peak_red_16_20_kw"),                  C_NAVY),
        ("Current\n(SW)",          sw_pk,                                                    C_BLUE),
        ("Cost-based\n(West)",     get_val("Cost-based (West)", "peak_red_16_20_kw"),        C_GOLD),
        ("Current +\nBattery",     get_val("Current + Battery", "peak_red_16_20_kw"),        C_GRAY),
        ("Cost-based\n+ Bat VPP",  get_val("Cost-based + Battery VPP", "peak_red_16_20_kw"), C_TEAL),
    ]
    x1 = np.arange(len(pk_items))
    ax.bar(x1, [p[1] for p in pk_items], width=0.56, color=[p[2] for p in pk_items], edgecolor="white", zorder=3)
    for i, p in enumerate(pk_items):
        ax.text(i, p[1] + 0.08, f"{p[1]:.2f} kW", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_xticks(x1); ax.set_xticklabels([p[0] for p in pk_items], fontsize=6.8)
    ax.set_ylabel("Summer 16:00 to 20:00 Avg. (kW)"); ax.set_ylim(0, 4.1)
    ax.set_title("(b) Summer Peak Demand Reduction (16:00 to 20:00)")
    fig.suptitle("Fig. 4. Utility Cost-Shift Tradeoff (MISO PY 2026/27 PRA $46.06/kW-yr) and Summer Peak Reduction", fontsize=9.1, fontweight="bold", y=1.02)
    plt.tight_layout(w_pad=2.2)
    fig.savefig(os.path.join(FIG_DIR, "fig4_cost_shift_tradeoff.png"))
    plt.close(fig)

    # FIG 5: Payback Waterfall (Standardized Names, Escaped $ in Title)
    fig, ax = plt.subplots(figsize=(7.4, 2.9))
    pb_base   = get_val("Current", "simple_payback_yr")
    pb_mkt_ev = get_val("Current + Hybrid EV", "simple_payback_yr")
    pb_mkt_r  = get_val("Current + levers ($2.87/W)", "simple_payback_yr")
    pb_cur_4  = get_val("Current + levers ($2.00/W target)", "simple_payback_yr")
    pb_cb_4   = get_val("Cost-based + levers ($2.00/W target)", "simple_payback_yr")
    pb_ca     = get_val("California high self-use", "simple_payback_yr")

    labels5 = [
        "Current\n($2.87/W)",
        "Step 1:\nHybrid EV only\n(57% days)",
        "Step 2:\n$4k rebate\n(@ $2.87/W)",
        "Current +\nlevers\n($2.87/W)",
        "Step 3:\n$2.00/W\ntarget",
        "Current +\nlevers\n($2.00/W)",
        "Cost-based +\nlevers\n($2.00/W)",
        "California\nhigh SU\n($2.54/W)",
    ]
    d1, d2, d3 = pb_mkt_ev - pb_base, pb_mkt_r - pb_mkt_ev, pb_cur_4 - pb_mkt_r
    bottoms = [0, pb_mkt_ev, pb_mkt_r, 0, pb_cur_4, 0, 0, 0]
    heights = [pb_base, abs(d1), abs(d2), pb_mkt_r, abs(d3), pb_cur_4, pb_cb_4, pb_ca]
    colors5 = [C_NAVY, C_TEAL, C_TEAL, "#3A7CA5", C_GOLD, C_BLUE, C_GRAY, C_AMBER]

    x5 = np.arange(len(labels5))
    ax.bar(x5, heights, bottom=bottoms, width=0.56, color=colors5, edgecolor="white", lw=0.8, zorder=3)
    for i, y_lvl in [(0, pb_base), (1, pb_mkt_ev), (3, pb_mkt_r), (4, pb_cur_4)]:
        ax.plot([i + 0.28, i + 0.72], [y_lvl, y_lvl], color=C_GRAY, lw=0.8, ls=":")
    vals5 = [f"{fmt1(pb_base)} yr", f"{d1:.1f} yr", f"{d2:.1f} yr", f"{fmt1(pb_mkt_r)} yr",
             f"{d3:.1f} yr", f"{fmt1(pb_cur_4)} yr", f"{fmt1(pb_cb_4)} yr", f"{fmt1(pb_ca)} yr"]
    for i, (b, h_v, txt) in enumerate(zip(bottoms, heights, vals5)):
        ax.text(i, b + h_v + 0.35, txt, ha="center", va="bottom", fontsize=7.2, fontweight="bold",
                color=C_NAVY if i != 7 else C_AMBER)
    ax.axhline(8.0, color=C_AMBER, ls="--", lw=1.0, zorder=2)
    ax.text(7.45, 8.35, "8-yr threshold", color=C_AMBER, fontsize=6.9, ha="right", fontweight="bold")
    ax.set_xticks(x5); ax.set_xticklabels(labels5, fontsize=6.6)
    ax.set_ylabel("Simple Cash Payback Period (Years)"); ax.set_ylim(0, 16.8)
    ax.set_title(r"Fig. 5. Payback Path: Current + levers (\$2.87/W = 10.8 yr) vs. Illustrative \$2.00/W Target (6.8 yr)", pad=9)
    fig.savefig(os.path.join(FIG_DIR, "fig5_multilever_waterfall.png"))
    plt.close(fig)

    print("Generated all 5 standardized-naming figures cleanly in:", FIG_DIR)


if __name__ == "__main__":
    build_all_figures()
